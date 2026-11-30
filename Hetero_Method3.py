"""
hetero_method3.py — Heterogeneous FL with MDS Coding (Method 3)
"""

import copy, math, argparse, itertools, os, pickle, fcntl, random, time
from collections import OrderedDict, defaultdict
import numpy as np
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from datasets import concatenate_datasets, load_from_disk

parser = argparse.ArgumentParser(description="Heterogeneous FL Method 3")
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
IID = args.iid.lower() in ('true','1','yes')

SEP = "="*52
def section(t): print(f"\n{SEP}\n  {t}\n{SEP}")
def sep():       print(SEP)

def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False
    os.environ["PYTHONHASHSEED"]=str(seed)

set_seed(args.seed)
g = torch.Generator().manual_seed(args.seed)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

num_clients = args.ne; num_helpers = args.nh
s1, s2      = args.s1, args.s2; NUM_ROUNDS = args.r
assert s1 < num_helpers and s2 < num_helpers

# [METHOD 3] Both groups use worst-case erasure for coding
s_worst = max(s1, s2)
k_worst = num_helpers - s_worst

section("EXPERIMENT CONFIGURATION")
print(f"  Method             : Heterogeneous Method 3  [Uniform MDS / Worst-case]")
print(f"  Method identity    : Both groups use MDS(s_worst); channel still drops s1/s2 naturally")
print(f"  Output file        : {args.output or '(stdout)'}")
print(f"  Device             : {device}")
print(f"  Seed               : {args.seed}")
print(f"  IID Split          : {IID}")
print(f"  Dataset path       : {args.dataset}")
print(f"  Total clients (ne) : {num_clients}")
print(f"  Helper nodes  (nh) : {num_helpers}")
print(f"  s1 (Group 1 nat.)  : {s1}")
print(f"  s2 (Group 2 nat.)  : {s2}")
print(f"  s_worst            : {s_worst}  (= max(s1,s2), used for coding BOTH groups)")
print(f"  k_worst            : {k_worst}  (= nh - s_worst)")
print(f"  Rounds             : {NUM_ROUNDS}")
print(f"  Local epochs       : {args.local_epochs}")
print(f"  Local batch size   : {args.local_batch_size}")
print(f"  Learning rate      : {args.lr}")
sep()

section("METHOD 3 CONFIG")
print(f"  Original Group 1 Erasure (s1)      : {s1}")
print(f"  Original Group 2 Erasure (s2)      : {s2}")
print(f"  Worst Erasure for Both Groups      : {s_worst}  (= max({s1},{s2}))")
print(f"  Coding Design                      : UNIFORM — both groups use s_worst")
print(f"  Data chunks per client (k_worst)   : {k_worst}  (= nh - s_worst = {num_helpers} - {s_worst})")
print(f"  NOTE: Channel drops s1={s1} helpers for Group 1, s2={s2} for Group 2.")
sep()

g1_size = args.group1_size if args.group1_size > 0 else num_clients//2
g2_size = num_clients - g1_size
group1_clients = list(range(g1_size))
group2_clients = list(range(g1_size, num_clients))
channel_erasures = [s1 if i in group1_clients else s2 for i in range(num_clients)]

section("CLIENT GROUPING  [Method 3]")
print(f"  Group 1 Clients : {group1_clients}")
print(f"  Group 2 Clients : {group2_clients}")
print(f"  Group 1 Size    : {g1_size}  (channel erasures = s1={s1})")
print(f"  Group 2 Size    : {g2_size}  (channel erasures = s2={s2})")
print(f"  Coding erasure  : s_worst={s_worst} applied to BOTH groups")
sep()

def generate_full_rank_matrix_with_identity(n, k, max_int=100, seed_offset=0):
    rng_state = torch.get_rng_state(); torch.manual_seed(args.seed+seed_offset)
    nh_total = n+k
    while True:
        G = torch.cat([torch.eye(n), torch.randint(0,max_int,(k,n),dtype=torch.float32)],dim=0)
        if all(torch.linalg.matrix_rank(G[list(r),:])>=n
               for r in itertools.combinations(range(nh_total),n)):
            torch.set_rng_state(rng_state); return G

MDS_WORST = generate_full_rank_matrix_with_identity(k_worst, s_worst, seed_offset=0).to(device)

MAX_PRINT=8
section("MDS CODE USED IN METHOD 3")
print(f"  Worst Erasure Used  : {s_worst}  (= max(s1={s1}, s2={s2}))")
print(f"  Data chunks k_worst : {k_worst}  (= nh - s_worst = {num_helpers} - {s_worst})")
print(f"  MDS Matrix Shape    : {tuple(MDS_WORST.shape)}")
if MDS_WORST.shape[0]<=MAX_PRINT and MDS_WORST.shape[1]<=MAX_PRINT:
    print("  MDS Matrix:"); print(MDS_WORST.cpu().numpy())
else:
    print(f"  MDS Matrix (first {MAX_PRINT} rows):"); print(MDS_WORST[:MAX_PRINT].cpu().numpy())
print(f"\n  Applied to Group 1 : YES  (s_worst={s_worst} used, channel drops s1={s1})")
print(f"  Applied to Group 2 : YES  (s_worst={s_worst} used, channel drops s2={s2})")
sep()

def generate_failure_matrix(ne, nh, erasures):
    fm=[[0]*nh for _ in range(ne)]; fd=defaultdict(list)
    for i in range(ne):
        failed=tuple(random.sample(range(nh),erasures[i]))
        fd[failed].append(i)
        for j in failed: fm[i][j]=1
    return fm, dict(fd)

GLOBAL_FAILURE_MATRIX, GLOBAL_FAILURE_DICT = generate_failure_matrix(
    num_clients, num_helpers, channel_erasures)

class FEMNISTNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1=nn.Conv2d(1,32,7,padding=3); self.act=nn.ReLU()
        self.pool=nn.MaxPool2d(2,2); self.conv2=nn.Conv2d(32,64,3,padding=1)
        self.fc=nn.Linear(64*7*7,62)
    def forward(self,x):
        x=x.reshape(-1,1,28,28)
        x=self.pool(self.act(self.conv1(x)))
        x=self.pool(self.act(self.conv2(x)))
        return self.fc(x.flatten(1))

metadata=[('conv1.weight',(32,1,7,7),1568),('conv1.bias',(32,),32),
          ('conv2.weight',(64,32,3,3),18432),('conv2.bias',(64,),64),
          ('fc.weight',(62,3136),194432),('fc.bias',(62,),62)]
p=sum(n for _,_,n in metadata)

def flatten_sd(sd): return torch.cat([sd[k].view(-1) for k,_,_ in metadata])
def rebuild_sd(flat):
    sd,c=OrderedDict(),0
    for k,sh,n in metadata: sd[k]=flat[c:c+n].view(sh); c+=n
    return sd
def split_tensor(tensor,num_parts):
    n=tensor.size(0); ps=math.ceil(n/num_parts)*num_parts
    if ps!=n: tensor=torch.cat([tensor,torch.zeros(ps-n,dtype=tensor.dtype,device=tensor.device)])
    return torch.stack(torch.split(tensor,ps//num_parts))
def rebuild_from_pieces(pieces,length=p): return pieces.reshape(-1)[:length]

chunk_size   = math.ceil(p / k_worst)
ceh_per_edge = num_helpers * chunk_size   

section("CEH — CLIENT-TO-HELPERS COMMUNICATION LOAD  [Method 3]")
print(f"  Model params p          : {p}")
print(f"  k_worst                 : {k_worst}")
print(f"  chunk_size = ceil(p/k)  : {chunk_size}")
print()
print(f"  Each client sends ALL nh={num_helpers} chunks (erasures at helper side).")
print()
print(f"  Per-edge CEH (both groups) : {ceh_per_edge} params")
print(f"    = nh * chunk_size = {num_helpers} * {chunk_size}")
print(f"    Normalized: nh/k_worst = {num_helpers}/{k_worst} = {num_helpers/k_worst:.4f}")
sep()

def compute_chm_decode(group1_clients, group2_clients, p, s1, s2, nh):

    g1_set = set(group1_clients)
    g2_set = set(group2_clients)

    patterns_total = set()
    patterns_g1    = set()
    patterns_g2    = set()
    for cid in range(len(channel_erasures)):
        pattern = tuple(j for j in range(nh) if GLOBAL_FAILURE_MATRIX[cid][j] == 1)

        if len(pattern) == s1:
            patterns_g1.add(pattern)
            patterns_total.add(pattern)

        elif len(pattern) == s2:
            patterns_g2.add(pattern)
            patterns_total.add(pattern)

        else:
            continue

    max_patterns = math.comb(nh, s1) + math.comb(nh, s2)

    if len(patterns_total) > max_patterns:
        print(f"  [WARNING] Pattern count {len(patterns_total)} exceeds theoretical max {max_patterns}")

    chm_decode_g1    = len(patterns_g1)    * p
    chm_decode_g2    = len(patterns_g2)    * p
    chm_decode_total = len(patterns_total) * p   

    return (chm_decode_total, chm_decode_g1, chm_decode_g2,
            len(patterns_g1), len(patterns_g2), len(patterns_total), max_patterns)


def compute_chm_comm(failure_matrix, group1_clients, group2_clients,
                     chunk_size, num_helpers):
    g1_set = set(group1_clients)
    g2_set = set(group2_clients)

    active_g1 = sum(
        1 for j in range(num_helpers)
        if any(failure_matrix[i][j] == 0 for i in g1_set)
    )
    active_g2 = sum(
        1 for j in range(num_helpers)
        if any(failure_matrix[i][j] == 0 for i in g2_set)
    )

    chm_comm_g1 = active_g1 * chunk_size
    chm_comm_g2 = active_g2 * chunk_size

    return chm_comm_g1, chm_comm_g2, active_g1, active_g2

class HFWrapper(Dataset):
    def __init__(self,ds): self.ds=ds; self.tfm=transforms.ToTensor()
    def __len__(self): return len(self.ds)
    def __getitem__(self,i):
        it=self.ds[i]; return self.tfm(it['image']),it['character']

def make_loader(ds,batch_size=32,shuffle=False):
    return DataLoader(HFWrapper(ds),batch_size=batch_size,shuffle=shuffle,
                      generator=g,num_workers=2,pin_memory=True)

section("DATASET  /  DATA SPLIT")
full_dataset=load_from_disk(args.dataset)["train"]
dataset_size=len(full_dataset)
indices=np.random.permutation(dataset_size)
base,rem=dataset_size//num_clients,dataset_size%num_clients
slices=[]
ptr=0
for i in range(num_clients):
    n_i=base+(1 if i<rem else 0); slices.append(indices[ptr:ptr+n_i].tolist()); ptr+=n_i

client_subsets,test_subsets=[],[]
for sl in slices:
    part=full_dataset.select(sl); sp=part.train_test_split(test_size=0.2,seed=args.seed)
    client_subsets.append(sp["train"]); test_subsets.append(sp["test"]); del part,sp

sizes=[len(ds) for ds in client_subsets]
print(f"  Split Type              : IID")
print(f"  Total Clients           : {num_clients}")
print(f"  Total Dataset Samples   : {dataset_size}")
print(f"  Samples Per Client (min): {min(sizes)}")
print(f"  Samples Per Client (max): {max(sizes)}")
print(f"  Samples Per Client (avg): {sum(sizes)/num_clients:.1f}")
test_data=concatenate_datasets(test_subsets); tot_size=sum(sizes)
print(f"  Total train samples     : {tot_size}")
print(f"  Total test  samples     : {len(test_data)}")
sep()

class Helper(OrderedDict):
    def __init__(self,hid): super().__init__(); self.hid=hid

helpers=[Helper(hid=j) for j in range(num_helpers)]

class Client:
    def __init__(self,cid,dataset):
        self.cid=cid; self.dataset=dataset; self.len_dataset=len(dataset)
        self.model_state=None; self.group=1 if cid in group1_clients else 2
        self.s=s_worst; self.k=k_worst; self.MDS_CODE=MDS_WORST

    def train_local(self,global_model,epochs,batch_size,lr):
        model=copy.deepcopy(global_model).to(device)
        loader=make_loader(self.dataset,batch_size=batch_size,shuffle=True)
        opt=optim.SGD(model.parameters(),lr=lr); crit=nn.CrossEntropyLoss()
        model.train()
        for _ in range(epochs):
            for X,y in loader:
                X,y=X.to(device,non_blocking=True),y.to(device,non_blocking=True)
                opt.zero_grad(); crit(model(X),y).backward(); opt.step()
        self.model_state=copy.deepcopy(model.state_dict())
        del model,opt,crit,loader
        if torch.cuda.is_available(): torch.cuda.empty_cache()

    def send_model_to_helper(self,failure_matrix):
        w=flatten_sd(self.model_state.copy())
        if w.device!=self.MDS_CODE.device: w=w.to(self.MDS_CODE.device)
        w=w*(self.len_dataset/tot_size)
        coded_w=self.MDS_CODE@split_tensor(w,self.k)
        for j in range(num_helpers):
            helpers[j][self.cid]=coded_w[j] if failure_matrix[self.cid][j]==0 else None

clients=[Client(cid=i,dataset=client_subsets[i]) for i in range(num_clients)]

def count_decode_ops_for_pattern(k, m):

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

_solve_ops, _, _, _ = count_decode_ops_for_pattern(k_worst, chunk_size)

class Master:
    def __init__(self,gm): self.global_model=gm

    def aggregate(self,failure_dict):
        final_parts=[]
        unique_patterns = set(failure_dict.keys())

        for pattern in unique_patterns:
            cid_list = failure_dict[pattern]

            avail = [h for h in range(num_helpers) if h not in pattern]
            helpers_curr = [helpers[x] for x in avail]

            if len(avail) < k_worst:
                continue

            avail_idx = torch.tensor(avail, device=device)
            A_sub = MDS_WORST[avail_idx, :][:k_worst, :]
            try:
                lu, piv = torch.linalg.lu_factor(A_sub)
            except RuntimeError:
                continue

            # Helpers sum the coded payloads from clients sharing this
            # erasure pattern; linear decoding then recovers their weighted
            # model sum in one solve.
            pieces = [
                torch.stack([h[cid] for cid in cid_list]).sum(dim=0)
                for h in helpers_curr
            ]
            B_rhs = torch.stack(pieces)[:k_worst, :]

            try:
                decoded_once = torch.linalg.lu_solve(lu, piv, B_rhs)
            except RuntimeError:
                continue

            final_parts.append(rebuild_from_pieces(decoded_once).clone().cpu())

            del B_rhs, decoded_once, pieces, A_sub, lu, piv

        # Count helper-side aggregation plus the final sum across patterns.
        agg_ops = (num_clients - 1) * p
        total_ops = agg_ops

        agg = torch.stack(final_parts).sum(dim=0).to(device)
        del final_parts
        return agg, total_ops

    def run_round(self,failure_matrix,failure_dict):
        print(f"  [DEBUG] Starting client training...")
        for i, cli in enumerate(clients):
            if i % 50 == 0:
                print(f"  [DEBUG] Training client {i}/{len(clients)}")
            cli.train_local(self.global_model,args.local_epochs,args.local_batch_size,args.lr)
            cli.send_model_to_helper(failure_matrix)
        print(f"  [DEBUG] Finished training all clients")
        print(f"  [DEBUG] Starting aggregation...")
        agg, round_ops = self.aggregate(failure_dict)
        if agg is None: return False, 0
        print(f"  Gradient norm : {agg.norm().item():.6f}")
        self.global_model.load_state_dict(rebuild_sd(agg))
        del agg
        if torch.cuda.is_available(): torch.cuda.empty_cache()
        return True, round_ops

    def evaluate(self,test_ds,batch_size=256):
        loader=make_loader(test_ds,batch_size=batch_size)
        model=self.global_model.to(device); crit=nn.CrossEntropyLoss()
        model.eval(); total=correct=total_loss=0
        with torch.no_grad():
            for X,y in loader:
                X,y=X.to(device),y.to(device); out=model(X)
                total_loss+=crit(out,y).item()*y.size(0)
                correct+=(out.argmax(1)==y).sum().item(); total+=y.size(0)
        return total_loss/total,correct/total

    def broadcast(self):
        sd=self.global_model.state_dict()
        for cli in clients: cli.model_state=copy.deepcopy(sd)

global_model=FEMNISTNet(); master=Master(global_model)
fl_acc,fl_loss=[],[]
chm_decode_total_exp=chm_decode_g1_exp=chm_decode_g2_exp=None
chm_comm_g1_exp=chm_comm_g2_exp=None
num_patterns_total_exp=num_patterns_g1_exp=num_patterns_g2_exp=None
max_patterns_exp=None
active_g1_exp=active_g2_exp=None
start_time=time.time()
round_times = []

all_patterns_seen = {}  

for rnd in range(1,NUM_ROUNDS+1):
    round_start_time = time.time()
    section(f"ROUND {rnd}")
    GLOBAL_FAILURE_MATRIX,GLOBAL_FAILURE_DICT=generate_failure_matrix(
        num_clients,num_helpers,channel_erasures)
    success, round_ops = master.run_round(GLOBAL_FAILURE_MATRIX,GLOBAL_FAILURE_DICT)
    if not success: print("  Round failed."); continue
    loss,acc=master.evaluate(test_data); master.broadcast()
    fl_acc.append(acc); fl_loss.append(loss)

    (d_total, d_g1, d_g2,
     np_g1, np_g2, np_total,
     max_patterns) = compute_chm_decode(
         group1_clients, group2_clients,
         p, s1, s2, num_helpers)

    (cc_g1, cc_g2,
     act_g1, act_g2) = compute_chm_comm(
         GLOBAL_FAILURE_MATRIX, group1_clients, group2_clients,
         chunk_size, num_helpers)

    if chm_decode_total_exp is None:
        chm_decode_total_exp   = d_total
        chm_decode_g1_exp      = d_g1
        chm_decode_g2_exp      = d_g2
        num_patterns_total_exp = np_total
        num_patterns_g1_exp    = np_g1
        num_patterns_g2_exp    = np_g2
        max_patterns_exp       = max_patterns
        chm_comm_g1_exp        = cc_g1
        chm_comm_g2_exp        = cc_g2
        active_g1_exp          = act_g1
        active_g2_exp          = act_g2

    for cid in range(num_clients):
        pattern = tuple(j for j in range(num_helpers) if GLOBAL_FAILURE_MATRIX[cid][j] == 1)
        if len(pattern) == s1 or len(pattern) == s2:
            avail = [h for h in range(num_helpers) if h not in pattern]
            if len(avail) >= k_worst:
                if pattern not in all_patterns_seen:
                    all_patterns_seen[pattern] = _solve_ops

    total_ops_all      = sum(all_patterns_seen.values())
    total_patterns_all = len(all_patterns_seen)


    print(f"\n  ── CHM (Decoding Cost — Pattern-Based) ──")
    print(f"  Total patterns                 : {np_total}")
    print(f"  Patterns in Group 1            : {np_g1}")
    print(f"  Patterns in Group 2            : {np_g2}")
    print(f"  CHM_decode_total               : {d_total} params")

    agg_ops         = (num_clients - 1) * p

    print(f"\n  ── CHM (Decoding Ops — pattern-level) ──")
    print(f"  Aggregation ops (this round)                : {agg_ops}")
    print(f"  Unique patterns seen (cumulative)           : {total_patterns_all}")
    print(f"  Total decode ops (unique patterns, cumulative) : {total_ops_all}")

    print(f"\n  ── CHM (Communication Load) ──")
    print(f"  CHM_comm_g1                    : {cc_g1} params")
    print(f"  CHM_comm_g2                    : {cc_g2} params")

    print(f"\n  ── Accuracy / Loss ──")
    print(f"  Test Accuracy : {acc:.6f}")
    print(f"  Test Loss     : {loss:.6f}")

    round_time = time.time() - round_start_time
    round_times.append(round_time)
    print(f"\n  ── Timing ──")
    print(f"  Round Time : {round_time:.2f} seconds")
    sep()

total_time=time.time()-start_time

section("FINAL SUMMARY  [Method 3]")
print(f"  Method                       : Heterogeneous Method 3")
print(f"  IID Data Split               : {IID}")
print(f"  Total Clients (ne)           : {num_clients}")
print(f"  Helper Nodes  (nh)           : {num_helpers}")
print(f"  Original Group 1 Erasure s1  : {s1}")
print(f"  Original Group 2 Erasure s2  : {s2}")
print(f"  Worst Erasure Used (s_worst) : {s_worst}")
print(f"  Group 1 size                 : {g1_size}")
print(f"  Group 2 size                 : {g2_size}")
print(f"  Total Rounds Run             : {len(fl_acc)}")
print(f"  Total Wall Time              : {total_time:.2f}s")
print()
print(f"  Accuracy per round : {[round(a,4) for a in fl_acc]}")
print(f"  Loss     per round : {[round(l,4) for l in fl_loss]}")
print()
print(f"  Final Accuracy     : {fl_acc[-1]:.6f}" if fl_acc else "  Final Accuracy : N/A")
print(f"  Final Loss         : {fl_loss[-1]:.6f}" if fl_loss else "  Final Loss    : N/A")
print()
print(f"  ── CEH (Client → Helpers, per edge client) ──")
print(f"  Per-edge CEH (both groups) : {ceh_per_edge} params")
print(f"    = nh * ceil(p/k_worst) = {num_helpers} * {chunk_size}  |  Normalized: {num_helpers/k_worst:.4f}")
print()
print(f"  ── CHM (Decoding Cost) ──")
print(f"  [Pattern space: Omega(s1={s1}) ∪ Omega(s2={s2})  — no s_worst filter]")
print(f"  [Theoretical max = C({num_helpers},{s1})+C({num_helpers},{s2}) = {math.comb(num_helpers,s1)}+{math.comb(num_helpers,s2)} = {math.comb(num_helpers,s1)+math.comb(num_helpers,s2)}]")
if chm_decode_total_exp is not None:
    print(f"  Total unique patterns      : {num_patterns_total_exp}  ≤ {max_patterns_exp}")
    print(f"  Patterns in Group 1 (s1={s1}): {num_patterns_g1_exp}  ≤ C({num_helpers},{s1})={math.comb(num_helpers,s1)}")
    print(f"  Patterns in Group 2 (s2={s2}): {num_patterns_g2_exp}  ≤ C({num_helpers},{s2})={math.comb(num_helpers,s2)}")
    print(f"  CHM_decode_total           : {chm_decode_total_exp} params")
    print(f"  CHM_decode_g1              : {chm_decode_g1_exp} params")
    print(f"  CHM_decode_g2              : {chm_decode_g2_exp} params")
else:
    print(f"  CHM (Decoding): N/A")
print()
print(f"  ── CHM (Decoding Cost — Operation Count) ──")
print(f"  [Both groups use k_worst={k_worst}, chunk_size={chunk_size} — uniform per Method 3]")
print(f"  [Exact ops/pattern = {_solve_ops}  (LU factorisation + forward/backward substitution)]")
print(f"  [Each unique pattern counted ONCE across ALL rounds]")
if total_patterns_all > 0:
    print(f"  Unique patterns seen (all rounds) : {total_patterns_all}  ≤ C({num_helpers},{s1})+C({num_helpers},{s2})={math.comb(num_helpers,s1)+math.comb(num_helpers,s2)}")
    print(f"  Total decode ops for unique patterns : {total_ops_all}")
    print(f"  Avg decode ops per unique pattern   : {total_ops_all / total_patterns_all:.2f}")
    print()
    print(f"  ── CHM (Full Master Cost — cumulative) ──")
    agg_ops_total = NUM_ROUNDS * (num_clients - 1) * p
    total_master_ops = total_ops_all + agg_ops_total
    print(f"  Aggregation ops ({NUM_ROUNDS} rounds)          : {agg_ops_total}")
    print(f"  Decode ops (unique patterns)        : {total_ops_all}")
    print(f"  Total master ops                    : {total_master_ops}")
else:
    print(f"  CHM_decode_ops             : N/A")
print()
print(f"  ── CHM (Communication Load) ──")
print(f"  [Payload-based. Each helper aggregates chunks → sends ONE vector]")
if chm_comm_g1_exp is not None:
    print(f"  Active helpers Group 1   : {active_g1_exp}  ×  chunk_size({chunk_size}) = {chm_comm_g1_exp} params")
    print(f"  Active helpers Group 2   : {active_g2_exp}  ×  chunk_size({chunk_size}) = {chm_comm_g2_exp} params")
    print(f"  CHM_comm_g1              : {chm_comm_g1_exp} params")
    print(f"  CHM_comm_g2              : {chm_comm_g2_exp} params")
else:
    print(f"  CHM (Communication): N/A")
print()
print(f"  ── Timing ──")
print(f"  Round Times        : {[round(t,2) for t in round_times]}")
print(f"  Avg Round Time     : {sum(round_times)/len(round_times):.2f} seconds" if round_times else "  Avg Round Time : N/A")
sep()

def save_exp_res(fname,key,val):
    if not os.path.exists(fname):
        with open(fname,'wb') as f: pickle.dump({},f)
    with open(fname,'rb+') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        try:
            try: data=pickle.load(f)
            except EOFError: data={}
            data[key]=val; f.seek(0); f.truncate(); pickle.dump(data,f)
        finally: fcntl.flock(f,fcntl.LOCK_UN)

exp_key=(num_clients,num_helpers,s1,s2,s_worst,NUM_ROUNDS,args.local_epochs,args.local_batch_size)
save_exp_res('cnn_amc_hetero_method3.pkl',exp_key,fl_acc)
save_exp_res('cnn_comm_hetero_method3.pkl',exp_key,{
    'ceh_per_edge': ceh_per_edge,
    'chm_decode_total': chm_decode_total_exp,
    'chm_decode_g1': chm_decode_g1_exp,
    'chm_decode_g2': chm_decode_g2_exp,
    'num_patterns_total': num_patterns_total_exp,
    'num_patterns_g1': num_patterns_g1_exp,
    'num_patterns_g2': num_patterns_g2_exp,
    'chm_comm_g1': chm_comm_g1_exp,
    'chm_comm_g2': chm_comm_g2_exp,
    'active_helpers_g1': active_g1_exp,
    'active_helpers_g2': active_g2_exp,
    'chm_decode_ops': total_ops_all,
})
print("Results saved."); print(f"Total experiment time: {total_time:.2f}s")
