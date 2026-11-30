"""
heterogeneous_method1.py — Heterogeneous FL with MDS Coding (Method 1)
Method 1: Two groups each use their own MDS matrix matched to s1 / s2.
"""

import copy, math, argparse, itertools, os, pickle, fcntl, random, time
from collections import OrderedDict, defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from datasets import concatenate_datasets, load_from_disk


# CLI

parser = argparse.ArgumentParser(description="Heterogeneous FL Method 1")
parser.add_argument('--ne',               type=int,   default=64)
parser.add_argument('--nh',               type=int,   default=6)
parser.add_argument('--s1',               type=int,   default=1)
parser.add_argument('--s2',               type=int,   default=3)
parser.add_argument('--r',                type=int,   default=20)
parser.add_argument('--local_epochs',     type=int,   default=2)
parser.add_argument('--local_batch_size', type=int,   default=32)
parser.add_argument('--lr',               type=float, default=0.03)
parser.add_argument('--seed',             type=int,   default=42)
parser.add_argument('--iid',              type=str,   default='True')
parser.add_argument('--dataset',          type=str,   default='femnist_data')
parser.add_argument('--group1_size',      type=int,   default=-1)
parser.add_argument('--output',           type=str,   default='')
args = parser.parse_args()
IID = args.iid.lower() in ('true', '1', 'yes')

SEP = "=" * 52
def section(t): print(f"\n{SEP}\n  {t}\n{SEP}")
def sep():       print(SEP)

def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)

set_seed(args.seed)
g = torch.Generator().manual_seed(args.seed)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Config
num_clients = args.ne
num_helpers = args.nh
s1, s2      = args.s1, args.s2
NUM_ROUNDS  = args.r

assert s1 < num_helpers and s2 < num_helpers

section("EXPERIMENT CONFIGURATION")
print(f"  Method             : Heterogeneous Method 1  [Group-MDS: separate coding matrix per group]")
print(f"  Method identity    : Each group uses its own MDS matched to s1/s2; no cross-group reuse")
print(f"  Output file        : {args.output or '(stdout)'}")
print(f"  Device             : {device}")
print(f"  Seed               : {args.seed}")
print(f"  IID Split          : {IID}")
print(f"  Dataset path       : {args.dataset}")
print(f"  Total clients (ne) : {num_clients}")
print(f"  Helper nodes  (nh) : {num_helpers}")
print(f"  s1 (Group 1 eras.) : {s1}")
print(f"  s2 (Group 2 eras.) : {s2}")
print(f"  Rounds             : {NUM_ROUNDS}")
print(f"  Local epochs       : {args.local_epochs}")
print(f"  Local batch size   : {args.local_batch_size}")
print(f"  Learning rate      : {args.lr}")
sep()

# Grouping
g1_size = args.group1_size if args.group1_size > 0 else num_clients // 2
g2_size = num_clients - g1_size
group1_clients = list(range(g1_size))
group2_clients = list(range(g1_size, num_clients))
client_erasures = [s1 if i in group1_clients else s2 for i in range(num_clients)]

section("CLIENT GROUPING  [Method 1]")
print(f"  Group 1 Clients : {group1_clients}")
print(f"  Group 2 Clients : {group2_clients}")
print(f"  Group 1 Size    : {g1_size}")
print(f"  Group 2 Size    : {g2_size}")
sep()

# MDS
def generate_full_rank_matrix_with_identity(n, k, max_int=100, seed_offset=0):
    rng_state = torch.get_rng_state()
    torch.manual_seed(args.seed + seed_offset)
    nh_total = n + k
    while True:
        G = torch.cat([torch.eye(n),
                       torch.randint(0, max_int, (k, n), dtype=torch.float32)], dim=0)
        if all(torch.linalg.matrix_rank(G[list(rows),:]) >= n
               for rows in itertools.combinations(range(nh_total), n)):
            torch.set_rng_state(rng_state)
            return G

k1 = num_helpers - s1
k2 = num_helpers - s2
MDS_s1 = generate_full_rank_matrix_with_identity(k1, s1, seed_offset=0).to(device)
MDS_s2 = generate_full_rank_matrix_with_identity(k2, s2, seed_offset=1).to(device)
MDS_CODES = {s1: MDS_s1, s2: MDS_s2}

MAX_PRINT = 8
section("MDS CODE : GROUP 1  [Method 1]")
print(f"  Erasure tolerance s1 = {s1}")
print(f"  Data chunks k1       = {k1}  (= nh - s1 = {num_helpers} - {s1})")
print(f"  MDS Matrix Shape     = {tuple(MDS_s1.shape)}")
if MDS_s1.shape[0] <= MAX_PRINT and MDS_s1.shape[1] <= MAX_PRINT:
    print("  MDS Matrix:"); print(MDS_s1.cpu().numpy())
else:
    print(f"  MDS Matrix (first {MAX_PRINT} rows):"); print(MDS_s1[:MAX_PRINT].cpu().numpy())
sep()

section("MDS CODE : GROUP 2  [Method 1]")
print(f"  Erasure tolerance s2 = {s2}")
print(f"  Data chunks k2       = {k2}  (= nh - s2 = {num_helpers} - {s2})")
print(f"  MDS Matrix Shape     = {tuple(MDS_s2.shape)}")
if MDS_s2.shape[0] <= MAX_PRINT and MDS_s2.shape[1] <= MAX_PRINT:
    print("  MDS Matrix:"); print(MDS_s2.cpu().numpy())
else:
    print(f"  MDS Matrix (first {MAX_PRINT} rows):"); print(MDS_s2[:MAX_PRINT].cpu().numpy())
sep()


# Model

class FEMNISTNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 7, padding=3)
        self.act   = nn.ReLU()
        self.pool  = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.fc    = nn.Linear(64*7*7, 62)
    def forward(self, x):
        x = x.reshape(-1,1,28,28)
        x = self.pool(self.act(self.conv1(x)))
        x = self.pool(self.act(self.conv2(x)))
        return self.fc(x.flatten(1))

metadata = [('conv1.weight',(32,1,7,7),1568),('conv1.bias',(32,),32),
            ('conv2.weight',(64,32,3,3),18432),('conv2.bias',(64,),64),
            ('fc.weight',(62,3136),194432),('fc.bias',(62,),62)]
p = sum(n for _,_,n in metadata)

def flatten_sd(sd):  return torch.cat([sd[k].view(-1) for k,_,_ in metadata])
def rebuild_sd(flat):
    sd, c = OrderedDict(), 0
    for k,sh,n in metadata: sd[k]=flat[c:c+n].view(sh); c+=n
    return sd

def split_tensor(tensor, num_parts):
    n = tensor.size(0)
    ps = math.ceil(n/num_parts)*num_parts
    if ps != n: tensor = torch.cat([tensor, torch.zeros(ps-n, dtype=tensor.dtype, device=tensor.device)])
    return torch.stack(torch.split(tensor, ps//num_parts))

def rebuild_from_pieces(pieces, length=p): return pieces.reshape(-1)[:length]
def payload_params(t): return 0 if t is None else t.numel()

chunk_size_g1 = math.ceil(p / k1)   # params per coded chunk, grp 1
chunk_size_g2 = math.ceil(p / k2)   #grp 2 
ceh_per_edge_g1 = num_helpers * chunk_size_g1
ceh_per_edge_g2 = num_helpers * chunk_size_g2

section("CEH — CLIENT-TO-HELPERS COMMUNICATION LOAD  [Method 1]")
print(f"  Model params p             : {p}")
print(f"  Group 1: k1={k1}, chunk_size=ceil(p/k1)=ceil({p}/{k1})={chunk_size_g1}")
print(f"  Group 2: k2={k2}, chunk_size=ceil(p/k2)=ceil({p}/{k2})={chunk_size_g2}")
print()
print(f"  Each client sends ALL nh={num_helpers} coded chunks (erasures at helper side).")
print()
print(f"  Per-edge CEH Group 1 : {ceh_per_edge_g1} params")
print(f"    = nh * chunk_size_g1 = {num_helpers} * {chunk_size_g1}")
print(f"    Normalized: nh/k1 = {num_helpers}/{k1} = {num_helpers/k1:.4f}")
print()
print(f"  Per-edge CEH Group 2 : {ceh_per_edge_g2} params")
print(f"    = nh * chunk_size_g2 = {num_helpers} * {chunk_size_g2}")
print(f"    Normalized: nh/k2 = {num_helpers}/{k2} = {num_helpers/k2:.4f}")
sep()


# CHM — TWO SEPARATE METRICS (Method 1)

def compute_chm_decode(failure_matrix, group1_clients, group2_clients, p):
    
    #CHM (Decoding Cost) — pattern-based, computed STRICTLY per group.
    
    g1_set = set(group1_clients)

    patterns_g1 = set()
    patterns_g2 = set()

    for cid, row in enumerate(failure_matrix):
        failed = tuple(j for j in range(len(row)) if row[j] == 1)

        if cid in g1_set:
            patterns_g1.add(failed)
        else:
            patterns_g2.add(failed)

    chm_decode_g1    = len(patterns_g1) * p
    chm_decode_g2    = len(patterns_g2) * p
    chm_decode_total = chm_decode_g1 + chm_decode_g2   

    return (chm_decode_total, chm_decode_g1, chm_decode_g2,
            len(patterns_g1), len(patterns_g2))


def compute_chm_comm(failure_matrix, group1_clients, group2_clients,
                     chunk_size_g1, chunk_size_g2, num_helpers):
    
    #CHM (Communication Load) — payload.
    
    active_g1 = sum(
        1 for j in range(num_helpers)
        if any(failure_matrix[i][j] == 0 for i in group1_clients)
    )
    active_g2 = sum(
        1 for j in range(num_helpers)
        if any(failure_matrix[i][j] == 0 for i in group2_clients)
    )

    chm_comm_g1 = active_g1 * chunk_size_g1
    chm_comm_g2 = active_g2 * chunk_size_g2

    return chm_comm_g1, chm_comm_g2, active_g1, active_g2


# Failure matrix

def generate_failure_matrix(ne, nh, erasures):
    fm = [[0]*nh for _ in range(ne)]
    fd = defaultdict(list)
    for i in range(ne):
        failed = tuple(random.sample(range(nh), erasures[i]))
        fd[failed].append(i)
        for j in failed: fm[i][j] = 1
    return fm, dict(fd)

GLOBAL_FAILURE_MATRIX, GLOBAL_FAILURE_DICT = generate_failure_matrix(
    num_clients, num_helpers, client_erasures)


# Dataset

class HFWrapper(Dataset):
    def __init__(self, ds):
        self.ds  = ds
        self.tfm = transforms.ToTensor()
    def __len__(self): return len(self.ds)
    def __getitem__(self, i):
        it = self.ds[i]
        return self.tfm(it['image']), it['character']

def make_loader(ds, batch_size=32, shuffle=False):
    return DataLoader(HFWrapper(ds), batch_size=batch_size, shuffle=shuffle,
                      generator=g, num_workers=2, pin_memory=True)

section("DATASET  /  DATA SPLIT")
full_dataset = load_from_disk(args.dataset)["train"]
dataset_size = len(full_dataset)
indices   = np.random.permutation(dataset_size)
base, rem = dataset_size // num_clients, dataset_size % num_clients
client_index_slices = []
ptr = 0
for i in range(num_clients):
    n_i = base + (1 if i < rem else 0)
    client_index_slices.append(indices[ptr:ptr+n_i].tolist()); ptr += n_i

client_subsets, test_subsets = [], []
for sl in client_index_slices:
    part = full_dataset.select(sl)
    sp   = part.train_test_split(test_size=0.2, seed=args.seed)
    client_subsets.append(sp["train"]); test_subsets.append(sp["test"])
    del part, sp

sizes = [len(ds) for ds in client_subsets]
print(f"  Split Type              : IID")
print(f"  Total Clients           : {num_clients}")
print(f"  Total Dataset Samples   : {dataset_size}")
print(f"  Samples Per Client (min): {min(sizes)}")
print(f"  Samples Per Client (max): {max(sizes)}")
print(f"  Samples Per Client (avg): {sum(sizes)/num_clients:.1f}")
test_data = concatenate_datasets(test_subsets)
tot_size  = sum(sizes)
print(f"  Total train samples     : {tot_size}")
print(f"  Total test  samples     : {len(test_data)}")
sep()


# Helpers / Clients / Master

class Helper(OrderedDict):
    def __init__(self, hid): super().__init__(); self.hid = hid

helpers = [Helper(hid=j) for j in range(num_helpers)]

class Client:
    def __init__(self, cid, dataset, erasures):
        self.cid = cid; self.dataset = dataset
        self.len_dataset = len(dataset)
        self.model_state = None
        self.s = erasures; self.k = num_helpers - erasures
        self.MDS_CODE = MDS_CODES[erasures]
        self.group = 1 if cid in group1_clients else 2

    def train_local(self, global_model, epochs, batch_size, lr):
        model  = copy.deepcopy(global_model).to(device)
        loader = make_loader(self.dataset, batch_size=batch_size, shuffle=True)
        opt    = optim.SGD(model.parameters(), lr=lr)
        crit   = nn.CrossEntropyLoss()
        model.train()
        for _ in range(epochs):
            for X, y in loader:
                X, y = X.to(device, non_blocking=True), y.to(device, non_blocking=True)
                opt.zero_grad(); crit(model(X), y).backward(); opt.step()
        self.model_state = copy.deepcopy(model.state_dict())
        del model, opt, crit, loader
        if torch.cuda.is_available(): torch.cuda.empty_cache()

    def send_model_to_helper(self, failure_matrix):
        """
        [CEH MODEL] Client sends ALL nh coded chunks to helpers.
        Erasures are then applied at the helper side:
        """
        w = flatten_sd(self.model_state.copy())
        if w.device != self.MDS_CODE.device: w = w.to(self.MDS_CODE.device)
        w = w * (self.len_dataset / tot_size)
        split_w = split_tensor(w, self.k)       
        coded_w = self.MDS_CODE @ split_w        
        for j in range(num_helpers):
            # Erasure applied at helper 
            helpers[j][self.cid] = coded_w[j] if failure_matrix[self.cid][j] == 0 else None

clients = [Client(cid=i, dataset=client_subsets[i], erasures=client_erasures[i])
           for i in range(num_clients)]


#counter for decoding

def count_decode_ops_for_pattern(k, m):
    #Count exact scalar arithmetic operations for decoding one erasure pattern.
    
    lu_ops = 0
    for j in range(k):
        elim_rows = k - j - 1
        lu_ops += elim_rows            
        lu_ops += elim_rows * elim_rows  
        lu_ops += elim_rows * elim_rows  

    fwd_ops = 0
    for i in range(k):
        fwd_ops += i * m   
        fwd_ops += i * m   

    bwd_ops = 0
    for i in range(k):
        bwd_ops += (k - 1 - i) * m   
        bwd_ops += (k - 1 - i) * m   
        bwd_ops += m                 

    total_ops = lu_ops + fwd_ops + bwd_ops
    return total_ops, lu_ops, fwd_ops, bwd_ops

class Master:
    def __init__(self, global_model): self.global_model = global_model

    def aggregate(self, failure_dict):
        pattern_s_groups = defaultdict(list)
        for failed_key, cid_list in failure_dict.items():
            for cid in cid_list:
                pattern_s_groups[(failed_key, clients[cid].s)].append(cid)

        final_parts = []

        for (failed_key, s_val), cid_list in pattern_s_groups.items():
            avail = [h for h in range(num_helpers) if h not in failed_key]
            helpers_curr = [helpers[x] for x in avail]

            if cid_list:
                avail_idx = torch.tensor(avail, device=device)
                # Helpers aggregate all clients sharing this pattern before
                # the master decodes the group sum. Decoding one client's
                # payload and repeating it would discard the other clients.
                sub       = clients[cid_list[0]].MDS_CODE[avail_idx, :]

                try:
                    lu, piv = torch.linalg.lu_factor(sub)
                except RuntimeError:
                    print(f"Singular matrix for pattern {failed_key}, s={s_val}.")
                    return None, 0

                fin_rep = torch.stack([
                    torch.stack([h[cid] for cid in cid_list]).sum(dim=0)
                    for h in helpers_curr
                ])
                try:
                    decoded_once = torch.linalg.lu_solve(lu, piv, fin_rep)
                except RuntimeError:
                    print(f" lu_solve failed for pattern {failed_key}, s={s_val}.")
                    return None, 0

                final_parts.append(rebuild_from_pieces(decoded_once).clone().cpu())

                del fin_rep, decoded_once

        # Count the additions needed to combine all client contributions.
        # This includes helper-side sums plus the final sum of decoded groups.
        agg_ops = (num_clients - 1) * p
        total_ops = agg_ops
        

        agg = torch.stack(final_parts).sum(dim=0).to(device)
        del final_parts
        return agg, total_ops

    def run_round(self, failure_matrix, failure_dict):
        for cli in clients:
            cli.train_local(self.global_model, args.local_epochs,
                            args.local_batch_size, args.lr)
            cli.send_model_to_helper(failure_matrix)
        agg, round_ops = self.aggregate(failure_dict)
        if agg is None: return False, 0
        print(f"  Gradient norm : {agg.norm().item():.6f}")
        self.global_model.load_state_dict(rebuild_sd(agg))
        del agg
        if torch.cuda.is_available(): torch.cuda.empty_cache()
        return True, round_ops

    def evaluate(self, test_ds, batch_size=256):
        loader = make_loader(test_ds, batch_size=batch_size)
        model  = self.global_model.to(device)
        crit   = nn.CrossEntropyLoss()
        model.eval(); total = correct = total_loss = 0
        with torch.no_grad():
            for X, y in loader:
                X, y = X.to(device), y.to(device)
                out  = model(X)
                total_loss += crit(out, y).item() * y.size(0)
                correct    += (out.argmax(1)==y).sum().item()
                total      += y.size(0)
        return total_loss/total, correct/total

    def broadcast(self):
        sd = self.global_model.state_dict()
        for cli in clients: cli.model_state = copy.deepcopy(sd)


# Training loop

global_model = FEMNISTNet()
master       = Master(global_model)
fl_acc, fl_loss = [], []

chm_decode_total_exp = None
chm_decode_g1_exp    = None
chm_decode_g2_exp    = None
num_patterns_g1_exp  = None
num_patterns_g2_exp  = None

chm_comm_g1_exp  = None
chm_comm_g2_exp  = None
active_g1_exp    = None
active_g2_exp    = None

chm_decode_ops_exp = None

start_time = time.time()
round_times = []

all_patterns_seen = {}   

for rnd in range(1, NUM_ROUNDS + 1):
    round_start_time = time.time()
    section(f"ROUND {rnd}")
    GLOBAL_FAILURE_MATRIX, GLOBAL_FAILURE_DICT = generate_failure_matrix(
        num_clients, num_helpers, client_erasures)

    success, round_ops = master.run_round(GLOBAL_FAILURE_MATRIX, GLOBAL_FAILURE_DICT)
    if not success:
        print("  Round failed (singular matrix)."); continue

    loss, acc = master.evaluate(test_data)
    master.broadcast()
    fl_acc.append(acc); fl_loss.append(loss)
    
    (d_total, d_g1, d_g2,
     np_g1, np_g2) = compute_chm_decode(
         GLOBAL_FAILURE_MATRIX, group1_clients, group2_clients, p)

    (cc_g1, cc_g2,
     act_g1, act_g2) = compute_chm_comm(
         GLOBAL_FAILURE_MATRIX, group1_clients, group2_clients,
         chunk_size_g1, chunk_size_g2, num_helpers)

    if chm_decode_total_exp is None:
        chm_decode_total_exp = d_total
        chm_decode_g1_exp    = d_g1
        chm_decode_g2_exp    = d_g2
        num_patterns_g1_exp  = np_g1
        num_patterns_g2_exp  = np_g2
        chm_comm_g1_exp      = cc_g1
        chm_comm_g2_exp      = cc_g2
        active_g1_exp        = act_g1
        active_g2_exp        = act_g2
        chm_decode_ops_exp   = round_ops

    g1_set_local = set(group1_clients)
    for cid, row in enumerate(GLOBAL_FAILURE_MATRIX):
        failed = tuple(j for j in range(num_helpers) if row[j] == 1)
        grp    = 'g1' if cid in g1_set_local else 'g2'
        key    = (grp, failed)
        if key not in all_patterns_seen:
            s_val             = s1 if grp == 'g1' else s2
            k_loc             = num_helpers - s_val
            m_loc             = math.ceil(p / k_loc)
            exact_ops, _, _, _ = count_decode_ops_for_pattern(k_loc, m_loc)
            all_patterns_seen[key] = exact_ops
    total_ops_all      = sum(all_patterns_seen.values())
    total_patterns_all = len(all_patterns_seen)
    num_patterns = len(set(
        ('g1' if cid in group1_clients else 'g2',
         tuple(j for j in range(num_helpers) if GLOBAL_FAILURE_MATRIX[cid][j] == 1))
        for cid in range(num_clients)
    ))
    

    print(f"\n   CHM (Decoding Cost — Pattern-Based) ")
    print(f"  Total patterns Group 1         : {np_g1}")
    print(f"  Total patterns Group 2         : {np_g2}")
    print(f"  CHM_decode_total               : {d_total} params")

    agg_ops         = (num_clients - 1) * p
    total_ops_round = round_ops + agg_ops
    effective_ops   = total_ops_round / total_patterns_all if total_patterns_all > 0 else 0

    print(f"\n   CHM (Decoding Ops — pattern-level) ")
    print(f"  Aggregation ops (this round)             : {round_ops}")
    print(f"  Unique patterns this round              : {num_patterns}")
    print(f"  Unique patterns seen (cumulative)       : {total_patterns_all}")
    if num_patterns > 0:
        print(f"  Ops per pattern (round, aggregation)    : {round_ops / num_patterns:.2f}")
    print(f"\n   CHM (Full Master Cost — this round) ")
    print(f"  Aggregation ops only (this round)       : {round_ops}")
    print(f"  Total decode ops (unique patterns, cumulative) : {total_ops_all}")
    print(f"  Effective ops per pattern               : {total_ops_all / total_patterns_all if total_patterns_all > 0 else 0:.2f}")

    print(f"\n   CHM (Communication Load) ")
    print(f"  CHM_comm_g1                    : {cc_g1} params")
    print(f"  CHM_comm_g2                    : {cc_g2} params")

    print(f"\n   Accuracy / Loss ")
    print(f"  Test Accuracy : {acc:.6f}")
    print(f"  Test Loss     : {loss:.6f}")

    round_time = time.time() - round_start_time
    round_times.append(round_time)
    print(f"\n   Timing ")
    print(f"  Round Time : {round_time:.2f} seconds")
    sep()

total_time = time.time() - start_time

section("FINAL SUMMARY  [Method 1]")
print(f"  Method              : Heterogeneous Method 1")
print(f"  IID Data Split      : {IID}")
print(f"  Total Clients (ne)  : {num_clients}")
print(f"  Helper Nodes  (nh)  : {num_helpers}")
print(f"  Group 1 size        : {g1_size}  (s1={s1})")
print(f"  Group 2 size        : {g2_size}  (s2={s2})")
print(f"  Total Rounds Run    : {len(fl_acc)}")
print(f"  Total Wall Time     : {total_time:.2f}s")
print()
print(f"  Accuracy per round  : {[round(a,4) for a in fl_acc]}")
print(f"  Loss     per round  : {[round(l,4) for l in fl_loss]}")
print()
print(f"  Final Accuracy      : {fl_acc[-1]:.6f}" if fl_acc else "  Final Accuracy : ")
print(f"  Final Loss          : {fl_loss[-1]:.6f}" if fl_loss else "  Final Loss    : ")
print()
print(f"   CEH (Client → Helpers, per edge client) ")
print(f"  Per-edge CEH Group 1 : {ceh_per_edge_g1} params")
print(f"    = nh * ceil(p/k1) = {num_helpers} * {chunk_size_g1}  |  Normalized: {num_helpers/k1:.4f}")
print(f"  Per-edge CEH Group 2 : {ceh_per_edge_g2} params")
print(f"    = nh * ceil(p/k2) = {num_helpers} * {chunk_size_g2}  |  Normalized: {num_helpers/k2:.4f}")
print()
print(f"   CHM (Decoding Cost) — pattern-based ")

if chm_decode_total_exp is not None:
    print(f"  Unique patterns Group 1   : {num_patterns_g1_exp}  → CHM_decode_g1 = {num_patterns_g1_exp} × p = {chm_decode_g1_exp}")
    print(f"  Unique patterns Group 2   : {num_patterns_g2_exp}  → CHM_decode_g2 = {num_patterns_g2_exp} × p = {chm_decode_g2_exp}")
    print(f"  CHM_decode_total          : {chm_decode_g1_exp} + {chm_decode_g2_exp} = {chm_decode_total_exp}")
    print(f"  ✔ No overlap: CHM_decode_g1 + CHM_decode_g2 = CHM_decode_total  (Method 1 is additive)")
else:
    print(f"  CHM_decode :  (no successful round)")
print()

if chm_decode_ops_exp is not None:
    avg_ops_per_pattern = total_ops_all / total_patterns_all if total_patterns_all > 0 else float('nan')
    agg_ops_rep         = (num_clients - 1) * p
    print(f"  Unique (group, pattern) pairs seen (all rounds) : {total_patterns_all}")
    print(f"  Total decode ops (unique patterns)    : {total_ops_all}")
    print(f"  Avg decode ops per unique pattern    : {avg_ops_per_pattern:.2f}")
    print()
    print(f"   CHM (Full Master Cost — representative round) ")
    print(f"  [Using Round 1 aggregation ops as representative]")
    print(f"  Aggregation ops (Round 1)             : {chm_decode_ops_exp}")
    print(f"  Total decode ops (cumulative, unique patterns) : {total_ops_all}")
    print(f"  Combined cost estimate                : {total_ops_all + agg_ops_rep}")
else:
    print(f"  CHM_decode_ops : (no successful round)")
print()
if chm_comm_g1_exp is not None:
    print(f"  Active helpers Group 1    : {active_g1_exp}")
    print(f"  Active helpers Group 2    : {active_g2_exp}")
    print(f"  CHM_comm_g1               : {chm_comm_g1_exp}  ({active_g1_exp} helpers × {chunk_size_g1})")
    print(f"    Per-client CHM_comm G1  : {chm_comm_g1_exp/g1_size:.1f}  (= CHM_comm_g1 / g1_size)")
    print(f"    Normalized  CHM_comm G1 : {active_g1_exp/k1:.4f}  (= active_helpers_g1 / k1)")
    print(f"  CHM_comm_g2               : {chm_comm_g2_exp}  ({active_g2_exp} helpers × {chunk_size_g2})")
    print(f"    Per-client CHM_comm G2  : {chm_comm_g2_exp/g2_size:.1f}  (= CHM_comm_g2 / g2_size)")
    print(f"    Normalized  CHM_comm G2 : {active_g2_exp/k2:.4f}  (= active_helpers_g2 / k2)")
else:
    print(f"  CHM_comm : (no successful round)")
print()
print(f"   Timing ")
print(f"  Round Times        : {[round(t,2) for t in round_times]}")
print(f"  Avg Round Time     : {sum(round_times)/len(round_times):.2f} seconds" if round_times else "  Avg Round Time : ")
sep()

def save_exp_res(fname, key, val):
    if not os.path.exists(fname):
        with open(fname,'wb') as f: pickle.dump({},f)
    with open(fname,'rb+') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            try:   data = pickle.load(f)
            except EOFError: data = {}
            data[key] = val; f.seek(0); f.truncate(); pickle.dump(data,f)
        finally: fcntl.flock(f, fcntl.LOCK_UN)

exp_key = (num_clients, num_helpers, s1, s2, NUM_ROUNDS,
           args.local_epochs, args.local_batch_size)
save_exp_res('cnn_amc_hetero_method1.pkl', exp_key, fl_acc)
save_exp_res('cnn_comm_hetero_method1.pkl', exp_key, {
    'ceh_per_edge_g1':   ceh_per_edge_g1,
    'ceh_per_edge_g2':   ceh_per_edge_g2,
    'chm_decode_total':  chm_decode_total_exp,
    'chm_decode_g1':     chm_decode_g1_exp,
    'chm_decode_g2':     chm_decode_g2_exp,
    'chm_comm_g1':       chm_comm_g1_exp,
    'chm_comm_g2':       chm_comm_g2_exp,
    'chm_decode_ops':    chm_decode_ops_exp})
print("Results saved."); print(f"Total experiment time: {total_time:.2f}s")
