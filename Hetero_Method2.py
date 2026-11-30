"""
hetero_method2.py — Heterogeneous FL with MDS Coding (Method 2)
Method 2: Better group gets FORCED EXTRA ERASURES so both groups effectively
           operate at s_target = max(s1,s2).
"""

import copy, math, argparse, itertools, os, pickle, fcntl, random, time
from collections import OrderedDict, defaultdict
import numpy as np
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from datasets import concatenate_datasets, load_from_disk

parser = argparse.ArgumentParser(description="Heterogeneous FL Method 2")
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

SEP="="*52
def section(t): print(f"\n{SEP}\n  {t}\n{SEP}")
def sep():       print(SEP)

def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False
    os.environ["PYTHONHASHSEED"]=str(seed)

set_seed(args.seed)
g=torch.Generator().manual_seed(args.seed)
device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')

num_clients=args.ne; num_helpers=args.nh
s1,s2=args.s1,args.s2; NUM_ROUNDS=args.r
assert s1<num_helpers and s2<num_helpers

# [METHOD 2] Target erasure and forced extra erasures
s_target=max(s1,s2); k_target=num_helpers-s_target
if s1<s2:
    better_group=1; extra_g1=s_target-s1; extra_g2=0
elif s2<s1:
    better_group=2; extra_g1=0; extra_g2=s_target-s2
else:
    better_group=None; extra_g1=0; extra_g2=0

section("EXPERIMENT CONFIGURATION")
print(f"  Method             : Heterogeneous Method 2  [Forced-Erasure: shared MDS + forced equalization]")
print(f"  Method identity    : Better group forcibly loses extra helpers so both operate at s_target")
print(f"  Output file        : {args.output or '(stdout)'}")
print(f"  Device             : {device}")
print(f"  Seed               : {args.seed}")
print(f"  IID Split          : {IID}")
print(f"  Dataset path       : {args.dataset}")
print(f"  Total clients (ne) : {num_clients}")
print(f"  Helper nodes  (nh) : {num_helpers}")
print(f"  s1 (Group 1 nat.)  : {s1}")
print(f"  s2 (Group 2 nat.)  : {s2}")
print(f"  s_target           : {s_target}  (= max(s1,s2))")
print(f"  k_target           : {k_target}  (= nh - s_target)")
print(f"  Rounds             : {NUM_ROUNDS}")
print(f"  Local epochs       : {args.local_epochs}")
print(f"  Local batch size   : {args.local_batch_size}")
print(f"  Learning rate      : {args.lr}")
sep()

section("METHOD 2 CONFIG  [Forced Erasure Equalization]")
print(f"  Original Group 1 Erasure (s1)        : {s1}")
print(f"  Original Group 2 Erasure (s2)        : {s2}")
print(f"  Target Erasure for Uniformity        : {s_target}  (= max(s1,s2))")
if better_group is None:
    print(f"  Groups already equal (s1==s2=={s1}). No forcing needed.")
else:
    print(f"  Better Group (lower natural erasure) : Group {better_group}")
    print(f"  Extra Erasures Forced on Group 1     : {extra_g1}")
    print(f"  Extra Erasures Forced on Group 2     : {extra_g2}")
    print()
    print(f"  HOW FORCING WORKS:")
    print(f"  Natural channel drops s1={s1} helpers for Group 1 clients.")
    print(f"  An ADDITIONAL {extra_g1} helper(s) are forcibly masked for Group 1,")
    print(f"  so Group 1 effectively loses {s_target} helpers total.")
    print(f"  This REDUCES the actual chunks Group 1 delivers to helpers,")
    print(f"  making CHM of Group 1 lower than in Method 3 (worst-case) (observable difference).")
sep()

g1_size=args.group1_size if args.group1_size>0 else num_clients//2
g2_size=num_clients-g1_size
group1_clients=list(range(g1_size))
group2_clients=list(range(g1_size,num_clients))

section("CLIENT GROUPING  [Method 2]")
print(f"  Group 1 Clients : {group1_clients}")
print(f"  Group 2 Clients : {group2_clients}")
print(f"  Group 1 Size    : {g1_size}  (natural s1={s1}, forced to s_target={s_target})")
print(f"  Group 2 Size    : {g2_size}  (natural s2={s2}, forced to s_target={s_target})")
sep()

def generate_full_rank_matrix_with_identity(n,k,max_int=100,seed_offset=0):
    rng_state=torch.get_rng_state(); torch.manual_seed(args.seed+seed_offset)
    nh_total=n+k
    while True:
        G=torch.cat([torch.eye(n),torch.randint(0,max_int,(k,n),dtype=torch.float32)],dim=0)
        if all(torch.linalg.matrix_rank(G[list(r),:])>=n
               for r in itertools.combinations(range(nh_total),n)):
            torch.set_rng_state(rng_state); return G

MDS_TARGET=generate_full_rank_matrix_with_identity(k_target,s_target,seed_offset=0).to(device)

MAX_PRINT=8
section("MDS / CODING CONFIG  [Method 2]")
print(f"  Target Effective Erasure : {s_target}  (after forced equalization)")
print(f"  Data chunks k_target     : {k_target}  (= nh - s_target = {num_helpers} - {s_target})")
print(f"  MDS Matrix Shape         : {tuple(MDS_TARGET.shape)}")
if MDS_TARGET.shape[0]<=MAX_PRINT and MDS_TARGET.shape[1]<=MAX_PRINT:
    print("  MDS Matrix:"); print(MDS_TARGET.cpu().numpy())
else:
    print(f"  MDS Matrix (first {MAX_PRINT} rows):"); print(MDS_TARGET[:MAX_PRINT].cpu().numpy())
print(f"\n  Applied to Group 1 : YES  (after forcing {extra_g1} extra erasures)")
print(f"  Applied to Group 2 : YES  (after forcing {extra_g2} extra erasures)")
sep()

def generate_failure_matrix_method2(ne,nh,s1,s2,g1_clients,extra_g1,extra_g2):
    """
    [METHOD 2] Natural erasures + forced extra erasures on better group.

    """
    fm=[[0]*nh for _ in range(ne)]; fd=defaultdict(list)
    g1_set=set(g1_clients)
    for i in range(ne):
        if i in g1_set: nat,extra=s1,extra_g1
        else:           nat,extra=s2,extra_g2
        natural_failed=set(random.sample(range(nh),nat))
        remaining=[h for h in range(nh) if h not in natural_failed]
        forced_extra=set(random.sample(remaining,extra)) if extra>0 and len(remaining)>=extra else set()
        all_failed=tuple(sorted(natural_failed|forced_extra))
        fd[all_failed].append(i)
        for j in all_failed: fm[i][j]=1
    return fm,dict(fd)

GLOBAL_FAILURE_MATRIX,GLOBAL_FAILURE_DICT=generate_failure_matrix_method2(
    num_clients,num_helpers,s1,s2,group1_clients,extra_g1,extra_g2)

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

chunk_size   = math.ceil(p/k_target)
ceh_per_edge = num_helpers * chunk_size

section("CEH — CLIENT-TO-HELPERS COMMUNICATION LOAD  [Method 2]")
print(f"  Model params p             : {p}")
print(f"  k_target                   : {k_target}")
print(f"  chunk_size = ceil(p/k)     : {chunk_size}")
print()
print(f"  Each client encodes with MDS_TARGET and sends ALL nh={num_helpers} chunks.")
print()
print(f"  Per-edge CEH (both groups) : {ceh_per_edge} params")
print(f"    = nh * ceil(p/k_target) = {num_helpers} * {chunk_size}  |  Normalized: {num_helpers/k_target:.4f}")
print()
print(f"  [KEY DIFFERENCE from Method 3]")
print(f"  CHM of Group {better_group} will be LOWER because forced erasures reduce")
print(f"  how many Group {better_group} chunks each helper actually receives.")
sep()

def compute_chm_decode_patterns(group1_clients, group2_clients, p):

    g1_set = set(group1_clients)
    g2_set = set(group2_clients)

    patterns_g1 = set()
    patterns_g2 = set()
    patterns_total = set()

    for cid, row in enumerate(GLOBAL_FAILURE_MATRIX):
        pattern = tuple(j for j in range(num_helpers) if row[j] == 1)
        if len(pattern) != s_target:
            print(f"Invalid pattern size {len(pattern)} for client {cid}: {pattern}")
            continue

        patterns_total.add(pattern)
        if cid in g1_set:
            patterns_g1.add(pattern)
        if cid in g2_set:
            patterns_g2.add(pattern)

    num_patterns_total = len(patterns_total)
    chm_decode_total   = num_patterns_total * p
    chm_decode_g1      = len(patterns_g1)   * p
    chm_decode_g2      = len(patterns_g2)   * p

    return (chm_decode_total, chm_decode_g1, chm_decode_g2,
            num_patterns_total, len(patterns_g1), len(patterns_g2))


def compute_chm_comm(failure_matrix, group1_clients, group2_clients,
                     chunk_size, num_helpers):
    active_g1 = sum(
        1 for j in range(num_helpers)
        if any(failure_matrix[i][j] == 0 for i in group1_clients)
    )
    active_g2 = sum(
        1 for j in range(num_helpers)
        if any(failure_matrix[i][j] == 0 for i in group2_clients)
    )

    chm_comm_g1 = active_g1 * chunk_size
    chm_comm_g2 = active_g2 * chunk_size

    return chm_comm_g1, chm_comm_g2, active_g1, active_g2


def count_decode_ops_for_pattern(k, m):
    
    lu_ops = 0
    for j in range(k - 1):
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


_actual_ops_per_pattern, _lu_ops_per, _fwd_ops_per, _bwd_ops_per = \
    count_decode_ops_for_pattern(k_target, chunk_size)

section("DECODE OPS CONFIG  [ Operation Count]")
print(f"  Counting mode :  arithmetic ops (mults + adds + divs)")
print(f"  k_target      : {k_target}  (LU matrix dimension)")
print(f"  chunk_size m  : {chunk_size}  (RHS columns per solve)")
print(f"  LU ops        : {_lu_ops_per}  (Gaussian elimination on {k_target}×{k_target} submatrix)")
print(f"  Fwd sub ops   : {_fwd_ops_per}  (Ly = B,  {k_target}×{chunk_size} RHS)")
print(f"  Bwd sub ops   : {_bwd_ops_per}  (Ux = y,  {k_target}×{chunk_size} RHS)")
print(f"  Total ops/pat : {_actual_ops_per_pattern}  (one pattern solve = LU + fwd + bwd)")
print(f"  Each unique erasure pattern is decoded ONCE; its op cost = {_actual_ops_per_pattern}")
sep()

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
slices=[]; ptr=0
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
        self.s=s_target; self.k=k_target; self.MDS_CODE=MDS_TARGET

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

class Master:
    def __init__(self,gm): self.global_model=gm

    def aggregate(self, failure_dict):

        final_parts  = []
        total_ops    = 0  

        unique_patterns = set(failure_dict.keys())

        for pattern in unique_patterns:
            cid_list = failure_dict[pattern]

            avail        = [h for h in range(num_helpers) if h not in pattern]
            helpers_curr = [helpers[x] for x in avail]
            if len(avail) < k_target:
                print(f"  Only {len(avail)} helpers available, need {k_target}.")
                return None, 0

            avail_idx = torch.tensor(avail, device=device)
            sub = MDS_TARGET[avail_idx, :][:k_target, :]

            try:
                lu, piv = torch.linalg.lu_factor(sub)
            except RuntimeError:
                print(f"  Singular matrix for pattern {pattern}.")
                return None, 0

            # Aggregate each helper's payloads for this shared failure
            # pattern, then decode the aggregate once. Repeating one client's
            # decoded model would omit every other client in the group.
            pieces = [
                torch.stack([h[cid] for cid in cid_list]).sum(dim=0)
                for h in helpers_curr
            ]
            fin = torch.stack(pieces)[:k_target, :]

            try:
                decoded_once = torch.linalg.lu_solve(lu, piv, fin)
            except RuntimeError:
                print(f"  Singular matrix for pattern {pattern}.")
                return None, 0

            k_actual = k_target
            m_actual = chunk_size
            pattern_ops, _, _, _ = count_decode_ops_for_pattern(k_actual, m_actual)
            total_ops += pattern_ops  

            final_parts.append(rebuild_from_pieces(decoded_once).clone().cpu())

            del fin, decoded_once, pieces

        agg = torch.stack(final_parts).sum(dim=0)

        # Count helper-side aggregation plus the final sum across patterns.
        agg_ops = (num_clients - 1) * p

        total_ops += agg_ops

        return agg, total_ops

    def run_round(self,failure_matrix,failure_dict):
        for cli in clients:
            cli.train_local(self.global_model,args.local_epochs,args.local_batch_size,args.lr)
            cli.send_model_to_helper(failure_matrix)
        result = self.aggregate(failure_dict)
        if result[0] is None: return False, 0
        agg, round_ops = result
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

chm_decode_patterns_total_exp = None
chm_decode_patterns_g1_exp    = None
chm_decode_patterns_g2_exp    = None
num_patterns_total_exp        = None
num_patterns_g1_exp           = None
num_patterns_g2_exp           = None
chm_decode_ops_exp            = None

chm_comm_g1_exp  = None
chm_comm_g2_exp  = None
active_g1_exp    = None
active_g2_exp    = None

start_time=time.time()
round_times = []

all_patterns_seen = {}   

for rnd in range(1,NUM_ROUNDS+1):
    round_start_time = time.time()
    section(f"ROUND {rnd}")
    GLOBAL_FAILURE_MATRIX,GLOBAL_FAILURE_DICT=generate_failure_matrix_method2(
        num_clients,num_helpers,s1,s2,group1_clients,extra_g1,extra_g2)
    success, round_ops = master.run_round(GLOBAL_FAILURE_MATRIX,GLOBAL_FAILURE_DICT)
    if not success: print("  Round failed."); continue
    loss,acc=master.evaluate(test_data); master.broadcast()
    fl_acc.append(acc); fl_loss.append(loss)

    (d_total, d_g1, d_g2,
     np_total, np_g1, np_g2) = compute_chm_decode_patterns(
         group1_clients, group2_clients, p)

    chm_decode_ops_round = round_ops

    (cc_g1, cc_g2,
     act_g1, act_g2) = compute_chm_comm(
         GLOBAL_FAILURE_MATRIX, group1_clients, group2_clients,
         chunk_size, num_helpers)

    if chm_decode_patterns_total_exp is None:
        chm_decode_patterns_total_exp = d_total
        chm_decode_patterns_g1_exp    = d_g1
        chm_decode_patterns_g2_exp    = d_g2
        num_patterns_total_exp        = np_total
        num_patterns_g1_exp           = np_g1
        num_patterns_g2_exp           = np_g2
        chm_decode_ops_exp            = chm_decode_ops_round
        chm_comm_g1_exp               = cc_g1
        chm_comm_g2_exp               = cc_g2
        active_g1_exp                 = act_g1
        active_g2_exp                 = act_g2

    for cid in range(num_clients):
        pattern = tuple(j for j in range(num_helpers) if GLOBAL_FAILURE_MATRIX[cid][j] == 1)
        if len(pattern) == s_target and pattern not in all_patterns_seen:
            pat_ops, _, _, _ = count_decode_ops_for_pattern(k_target, chunk_size)
            all_patterns_seen[pattern] = pat_ops

    total_ops_all      = sum(all_patterns_seen.values())  
    total_patterns_all = len(all_patterns_seen)
    num_patterns       = np_total   

    print(f"\n  ── CHM (Decoding Cost — Pattern-Based) ──")
    print(f"  Total patterns                 : {np_total}")
    print(f"  Patterns in Group 1            : {np_g1}")
    print(f"  Patterns in Group 2            : {np_g2}")
    print(f"  CHM_decode_total               : {d_total} params")

    agg_ops = (num_clients - 1) * p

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

section("FINAL SUMMARY  [Method 2]")
print(f"  Method                        : Heterogeneous Method 2")
print(f"  IID Data Split                : {IID}")
print(f"  Total Clients (ne)            : {num_clients}")
print(f"  Helper Nodes  (nh)            : {num_helpers}")
print(f"  Original Group 1 Erasure (s1) : {s1}")
print(f"  Original Group 2 Erasure (s2) : {s2}")
print(f"  Target Effective Erasure      : {s_target}")
print(f"  Better Group Forced           : {'Group '+str(better_group) if better_group else 'None (equal)'}")
print(f"  Extra Erasures on Group 1     : {extra_g1}")
print(f"  Extra Erasures on Group 2     : {extra_g2}")
print(f"  Group 1 size                  : {g1_size}")
print(f"  Group 2 size                  : {g2_size}")
print(f"  Total Rounds Run              : {len(fl_acc)}")
print(f"  Total Wall Time               : {total_time:.2f}s")
print()
print(f"  Accuracy per round : {[round(a,4) for a in fl_acc]}")
print(f"  Loss     per round : {[round(l,4) for l in fl_loss]}")
print()
print(f"  Final Accuracy     : {fl_acc[-1]:.6f}" if fl_acc else "  Final Accuracy : N/A")
print(f"  Final Loss         : {fl_loss[-1]:.6f}" if fl_loss else "  Final Loss    : N/A")
print()
print(f"  ── CEH (Client → Helpers, per edge client) ──")
print(f"  Per-edge CEH (both groups) : {ceh_per_edge} params")
print(f"    = nh * ceil(p/k_target) = {num_helpers} * {chunk_size}  |  Normalized: {num_helpers/k_target:.4f}")
print()
print(f"  ── CHM (Decoding Cost — Pattern-Based) — experimental ──")
print(f"  [One decoding problem counted per unique erasure pattern observed]")
print(f"  [failure_dict already encodes forced erasures on Group {better_group}]")
if chm_decode_patterns_total_exp is not None:
    shared_exp = num_patterns_g1_exp + num_patterns_g2_exp - num_patterns_total_exp
    print(f"  Unique patterns (this round) : {num_patterns_total_exp}  ← CHM_decode_patterns_total ground truth")
    print(f"  Unique patterns Group 1   : {num_patterns_g1_exp}  (includes {shared_exp} shared)")
    print(f"  Unique patterns Group 2   : {num_patterns_g2_exp}  (includes {shared_exp} shared)")
    print(f"  Shared across both groups : {shared_exp}  ← decoded ONCE, not twice")
    print(f"  CHM_decode_patterns_total : {chm_decode_patterns_total_exp}  ({num_patterns_total_exp} patterns × p={p})")
    print(f"  CHM_decode_patterns_g1    : {chm_decode_patterns_g1_exp}  ({num_patterns_g1_exp} patterns × p={p})")
    print(f"  CHM_decode_patterns_g2    : {chm_decode_patterns_g2_exp}  ({num_patterns_g2_exp} patterns × p={p})")
    print(f"  ⚠  NOTE: Patterns may be shared across groups — group-wise CHM_decode_patterns")
    print(f"     values are NOT additive.  CHM_decode_patterns_total is the true decoding cost.")
    print(f"     CHM_decode_patterns_g1 + CHM_decode_patterns_g2 = {chm_decode_patterns_g1_exp+chm_decode_patterns_g2_exp}"
          f"  vs  CHM_decode_patterns_total = {chm_decode_patterns_total_exp}"
          f"  (overlap = {shared_exp*p} params)")
else:
    print(f"  CHM_decode_patterns : N/A")
print()
print(f"  ── CHM (Decoding Cost — Actual Operation Count) ──")
print(f"  [Ops counted from actual LU + fwd-sub + bwd-sub steps, not a formula]")
print(f"  [Each unique pattern decoded ONCE; its op count added exactly once]")
print(f"  Breakdown per pattern solve (k={k_target}, m={chunk_size}):")
print(f"    LU factorisation ops       : {_lu_ops_per}")
print(f"    Forward substitution ops   : {_fwd_ops_per}  (Ly = B)")
print(f"    Backward substitution ops  : {_bwd_ops_per}  (Ux = y)")
print(f"    Total ops per pattern      : {_actual_ops_per_pattern}")
if chm_decode_ops_exp is not None:
    avg_ops_per_pattern = total_ops_all / total_patterns_all if total_patterns_all > 0 else float('nan')
    agg_ops_rep         = (num_clients - 1) * p
    total_ops_round_rep = chm_decode_ops_exp + agg_ops_rep
    effective_ops_rep   = total_ops_round_rep / total_patterns_all if total_patterns_all > 0 else float('nan')
    print(f"  Unique patterns seen (all rounds) : {total_patterns_all}")
    print(f"  Total actual ops for unique pats  : {total_ops_all}")
    print(f"  Avg decode ops per unique pattern : {avg_ops_per_pattern:.2f}")
else:
    print(f"  CHM_decode_ops : N/A")
print()
print(f"  ── CHM (Communication Load) — payload-based, experimental ──")
print(f"  [Each active helper sends ONE aggregated vector of size chunk_size={chunk_size}]")
print(f"  [failure_matrix includes forced erasures → fewer active helpers for Group {better_group}]")
if chm_comm_g1_exp is not None:
    print(f"  Active helpers Group 1    : {active_g1_exp}")
    print(f"  Active helpers Group 2    : {active_g2_exp}")
    print(f"  CHM_comm_g1               : {chm_comm_g1_exp}  ({active_g1_exp} helpers × {chunk_size})")
    print(f"    Per-client CHM_comm G1  : {chm_comm_g1_exp/g1_size:.1f}  (= CHM_comm_g1 / g1_size)")
    print(f"    Normalized  CHM_comm G1 : {active_g1_exp/k_target:.4f}  (= active_helpers_g1 / k_target)")
    print(f"  CHM_comm_g2               : {chm_comm_g2_exp}  ({active_g2_exp} helpers × {chunk_size})")
    print(f"    Per-client CHM_comm G2  : {chm_comm_g2_exp/g2_size:.1f}  (= CHM_comm_g2 / g2_size)")
    print(f"    Normalized  CHM_comm G2 : {active_g2_exp/k_target:.4f}  (= active_helpers_g2 / k_target)")
else:
    print(f"  CHM_comm : N/A")
print()
print(f"  ── Timing ──")
print(f"  Round Times        : {[round(t,2) for t in round_times]}")
print(f"  Avg Round Time     : {sum(round_times)/len(round_times):.2f} seconds" if round_times else "  Avg Round Time : N/A")
sep()

print(f"\n  ── CHM (Full Master Cost — cumulative) ──")
total_decode_ops = sum(all_patterns_seen.values())
aggregation_per_round = (num_clients - 1) * p
total_aggregation_ops = aggregation_per_round * NUM_ROUNDS
total_master_ops = total_decode_ops + total_aggregation_ops
print(f"  Aggregation ops (all rounds) : {total_aggregation_ops}")
print(f"  Decode ops (unique patterns) : {total_decode_ops}")
print(f"  Total master ops             : {total_master_ops}")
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

exp_key=(num_clients,num_helpers,s1,s2,s_target,NUM_ROUNDS,args.local_epochs,args.local_batch_size)
save_exp_res('cnn_amc_hetero_method2.pkl',exp_key,fl_acc)
save_exp_res('cnn_comm_hetero_method2.pkl',exp_key,
             {'ceh_per_edge':                  ceh_per_edge,
              'chm_decode_patterns_total':      chm_decode_patterns_total_exp,
              'chm_decode_patterns_g1':         chm_decode_patterns_g1_exp,
              'chm_decode_patterns_g2':         chm_decode_patterns_g2_exp,
              'chm_decode_patterns_shared':     (num_patterns_g1_exp + num_patterns_g2_exp
                                                 - num_patterns_total_exp),
              'chm_decode_ops':                 total_ops_all,
              'chm_comm_g1':                    chm_comm_g1_exp,
              'chm_comm_g2':                    chm_comm_g2_exp})
print("Results saved."); print(f"Total experiment time: {total_time:.2f}s")
