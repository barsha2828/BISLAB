import math
import random

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

SEED = 7
random.seed(SEED)
np.random.seed(SEED)

# =========================================================================
# 1. Data
# =========================================================================
raw = load_breast_cancer()
X_all = raw.data
y_all = (raw.target == 0).astype(int) # 1 = malignant, 0 = benign
FEATURE_NAMES = list(raw.feature_names)

X_tr, X_te, y_tr, y_te = train_test_split(
    X_all, y_all, test_size=0.3, stratify=y_all, random_state=SEED)

# Standardise with TRAINING statistics only (no test leakage)
MU, SD = X_tr.mean(axis=0), X_tr.std(axis=0)
X_tr = (X_tr - MU) / SD
X_te = (X_te - MU) / SD
N_FEATURES = X_tr.shape[1]

# =========================================================================
# 2. GEP alphabet and chromosome geometry
# =========================================================================
FUNCTIONS = {
    "+": 2, "-": 2, "*": 2, "/": 2,
    "X": 2, # max(a, b)
    "I": 2, # min(a, b)
    "Q": 1, # sqrt(|a|)
    "N": 1, # -a
}
TERMINALS = [f"x{i}" for i in range(N_FEATURES)] + ["?"] # '?' = constant

HEAD_LEN = 7
MAX_ARITY = max(FUNCTIONS.values())
TAIL_LEN = HEAD_LEN * (MAX_ARITY - 1) + 1 # t = h(n-1)+1
DC_LEN = TAIL_LEN # Dc domain is as long as tail
N_GENES = 3
N_RNC = 8 # random constants per gene
RNC_RANGE = (-3.0, 3.0)

# Evolution settings
POP_SIZE = 150
GENERATIONS = 300
RATES = dict(
    mutation=0.044, # per-position
    inversion=0.1,
    is_transp=0.1,
    ris_transp=0.1,
    gene_transp=0.1,
    one_point=0.3,
    two_point=0.3,
    gene_recomb=0.1,
    dc_mutation=0.044, # per-position
    dc_inversion=0.1,
    rnc_mutation=0.05, # per constant
)


# =========================================================================
# 3. Gene and Chromosome
# =========================================================================
class Gene:
    """head+tail (symbols) + Dc (indices into self.rnc)."""

    def __init__(self, head_tail=None, dc=None, rnc=None):
        if head_tail is None:
            head = [random.choice(list(FUNCTIONS) + TERMINALS) for _ in range(HEAD_LEN)]
            head[0] = random.choice(list(FUNCTIONS)) # avoid trivial genes
            tail = [random.choice(TERMINALS) for _ in range(TAIL_LEN)]
            head_tail = head + tail
            dc = [random.randrange(N_RNC) for _ in range(DC_LEN)]
            rnc = [random.uniform(*RNC_RANGE) for _ in range(N_RNC)]
        self.seq, self.dc, self.rnc = head_tail, dc, rnc

    def copy(self):
        return Gene(self.seq[:], self.dc[:], self.rnc[:])

    # ---------- Karva decoding (breadth-first) ----------
    def decode(self):
        """Return the ORF as a list of (symbol, child_indices, const_value)."""
        nodes = [[self.seq[0], [], None]]
        nxt, i = 1, 0
        while i < len(nodes):
            for _ in range(FUNCTIONS.get(nodes[i][0], 0)):
                nodes.append([self.seq[nxt], [], None])
                nodes[i][1].append(len(nodes) - 1)
                nxt += 1
            i += 1
        # '?' terminals read Dc in the order they appear in the ORF
        dc_ptr = 0
        for n in nodes:
            if n[0] == "?":
                n[2] = self.rnc[self.dc[dc_ptr]]
                dc_ptr += 1
        return nodes

    def evaluate(self, X):
        nodes = self.decode()
        # Evaluate bottom-up: children always have larger indices than parents
        vals = [None] * len(nodes)
        for k in range(len(nodes) - 1, -1, -1):
            sym, kids, const = nodes[k]
            if sym == "?":
                vals[k] = np.full(X.shape[0], const)
            elif sym.startswith("x"):
                vals[k] = X[:, int(sym[1:])]
            else:
                a = vals[kids[0]]
                b = vals[kids[1]] if len(kids) > 1 else None
                vals[k] = apply_fn(sym, a, b)
        return vals[0]

    def to_string(self, names=None):
        nodes = self.decode()

        def rec(k):
            sym, kids, const = nodes[k]
            if sym == "?":
                return f"{const:.3f}"
            if sym.startswith("x"):
                return names[int(sym[1:])] if names else sym
            a = rec(kids[0])
            if sym == "Q": return f"sqrt(|{a}|)"
            if sym == "N": return f"-({a})"
            b = rec(kids[1])
            if sym == "X": return f"max({a}, {b})"
            if sym == "I": return f"min({a}, {b})"
            return f"({a} {sym} {b})"

        return rec(0)

    def used_features(self):
        return {int(s[1:]) for s, _, _ in self.decode() if s.startswith("x")}


def apply_fn(sym, a, b):
    if sym == "+": return a + b
    if sym == "-": return a - b
    if sym == "*": return a * b
    if sym == "/": return np.divide(a, b, out=np.ones_like(a), where=np.abs(b) > 1e-6)
    if sym == "X": return np.maximum(a, b)
    if sym == "I": return np.minimum(a, b)
    if sym == "Q": return np.sqrt(np.abs(a))
    if sym == "N": return -a
    raise ValueError(sym)


class Chromosome:
    def __init__(self, genes=None):
        self.genes = genes if genes is not None else [Gene() for _ in range(N_GENES)]
        self.fitness = None

    def copy(self):
        return Chromosome([g.copy() for g in self.genes])

    def raw_output(self, X):
        with np.errstate(all="ignore"):
            out = sum(g.evaluate(X) for g in self.genes) # linking function '+'
        return np.nan_to_num(out, nan=0.0, posinf=1e6, neginf=-1e6)

    def predict(self, X):
        return (self.raw_output(X) > 0).astype(int)

    def size(self):
        return sum(len(g.decode()) for g in self.genes)


# =========================================================================
# 4. Fitness: sensitivity x specificity (Ferreira), 0..1000
# =========================================================================
def confusion(y_true, y_pred):
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    return tp, tn, fp, fn


def evaluate_fitness(ch):
    tp, tn, fp, fn = confusion(y_tr, ch.predict(X_tr))
    se = tp / (tp + fn) if tp + fn else 0.0
    sp = tn / (tn + fp) if tn + fp else 0.0
    # tiny parsimony pressure breaks ties in favour of shorter formulas
    ch.fitness = 1000.0 * se * sp - 0.05 * ch.size()
    return ch.fitness


# =========================================================================
# 5. Genetic operators (all work in place on copies)
# =========================================================================
def op_mutation(ch):
    for g in ch.genes:
        for i in range(HEAD_LEN + TAIL_LEN):
            if random.random() < RATES["mutation"]:
                pool = list(FUNCTIONS) + TERMINALS if i < HEAD_LEN else TERMINALS
                g.seq[i] = random.choice(pool)
        for i in range(DC_LEN):
            if random.random() < RATES["dc_mutation"]:
                g.dc[i] = random.randrange(N_RNC)
        for i in range(N_RNC):
            if random.random() < RATES["rnc_mutation"]:
                g.rnc[i] = float(np.clip(g.rnc[i] + random.gauss(0, 0.5), *RNC_RANGE))


def op_inversion(ch):
    """Reverse a random segment inside the head of one gene."""
    if random.random() < RATES["inversion"]:
        g = random.choice(ch.genes)
        i, j = sorted(random.sample(range(HEAD_LEN), 2))
        g.seq[i:j + 1] = g.seq[i:j + 1][::-1]


def op_dc_inversion(ch):
    if random.random() < RATES["dc_inversion"]:
        g = random.choice(ch.genes)
        i, j = sorted(random.sample(range(DC_LEN), 2))
        g.dc[i:j + 1] = g.dc[i:j + 1][::-1]


def _insert_into_head(g, frag, pos):
    """Insert fragment at pos in the head; head keeps its length, tail untouched."""
    head = g.seq[:HEAD_LEN]
    head = (head[:pos] + frag + head[pos:])[:HEAD_LEN]
    g.seq = head + g.seq[HEAD_LEN:]


def op_is_transposition(ch):
    if random.random() < RATES["is_transp"]:
        g = random.choice(ch.genes)
        L = random.randint(1, 3)
        src = random.randrange(HEAD_LEN + TAIL_LEN - L + 1)
        frag = g.seq[src:src + L]
        _insert_into_head(g, frag, random.randint(1, HEAD_LEN - 1)) # never the root


def op_ris_transposition(ch):
    if random.random() < RATES["ris_transp"]:
        g = random.choice(ch.genes)
        starts = [i for i in range(HEAD_LEN) if g.seq[i] in FUNCTIONS]
        if starts:
            s = random.choice(starts)
            frag = g.seq[s:s + random.randint(1, 3)]
            _insert_into_head(g, frag, 0)


def op_gene_transposition(ch):
    """Move a whole gene to the front of the chromosome."""
    if random.random() < RATES["gene_transp"] and N_GENES > 1:
        k = random.randrange(1, N_GENES)
        ch.genes.insert(0, ch.genes.pop(k))


def op_recombination(a, b):
    """Returns two children. Works on the concatenated head+tail strings
    (Dc and RNCs travel with their gene)."""
    r = random.random()
    L = HEAD_LEN + TAIL_LEN
    ca, cb = a.copy(), b.copy()
    if r < RATES["one_point"] + RATES["two_point"]:
        fa = [s for g in ca.genes for s in g.seq]
        fb = [s for g in cb.genes for s in g.seq]
        if r < RATES["one_point"]:
            p = random.randrange(1, len(fa))
            fa, fb = fa[:p] + fb[p:], fb[:p] + fa[p:]
        else:
            p, q = sorted(random.sample(range(1, len(fa)), 2))
            fa, fb = fa[:p] + fb[p:q] + fa[q:], fb[:p] + fa[p:q] + fb[q:]
        for k in range(N_GENES):
            ca.genes[k].seq = fa[k * L:(k + 1) * L]
            cb.genes[k].seq = fb[k * L:(k + 1) * L]
    elif r < RATES["one_point"] + RATES["two_point"] + RATES["gene_recomb"]:
        k = random.randrange(N_GENES) # swap an entire gene
        ca.genes[k], cb.genes[k] = cb.genes[k], ca.genes[k]
    return ca, cb


# =========================================================================
# 6. Roulette-wheel selection
# =========================================================================
def roulette(pop, n):
    fits = np.array([max(p.fitness, 0.0) for p in pop]) + 1e-9
    probs = fits / fits.sum()
    idx = np.random.choice(len(pop), size=n, p=probs)
    return [pop[i] for i in idx]


# =========================================================================
# 7. Evolution loop
# =========================================================================
def evolve():
    pop = [Chromosome() for _ in range(POP_SIZE)]
    best_ever = None
    for gen in range(GENERATIONS + 1):
        for ch in pop:
            evaluate_fitness(ch)
        pop.sort(key=lambda c: c.fitness, reverse=True)
        if best_ever is None or pop[0].fitness > best_ever.fitness:
            best_ever = pop[0].copy()
            best_ever.fitness = pop[0].fitness

        if gen % 30 == 0:
            acc = np.mean(pop[0].predict(X_tr) == y_tr)
            print(f"gen {gen:4d} | best fitness {pop[0].fitness:7.2f} / 1000 "
                  f"| train acc {acc:6.2%} | size {pop[0].size():3d}")
        if gen == GENERATIONS:
            break

        # Elitism: best individual is cloned unchanged
        new_pop = [pop[0].copy()]
        parents = roulette(pop, POP_SIZE)
        i = 0
        while len(new_pop) < POP_SIZE:
            c1, c2 = op_recombination(parents[i % POP_SIZE], parents[(i + 1) % POP_SIZE])
            i += 2
            for child in (c1, c2):
                op_mutation(child)
                op_inversion(child)
                op_dc_inversion(child)
                op_is_transposition(child)
                op_ris_transposition(child)
                op_gene_transposition(child)
                if len(new_pop) < POP_SIZE:
                    new_pop.append(child)
        pop = new_pop
    return best_ever


# =========================================================================
# 8. Report
# =========================================================================
def report(model):
    print("\n" + "=" * 72)
    print("EVOLVED DIAGNOSTIC FORMULA (features are standardised z-scores)")
    print("=" * 72)
    short = [n.replace(" ", "_") for n in FEATURE_NAMES]
    for k, g in enumerate(model.genes, 1):
        print(f" Gene {k}: {g.to_string(short)}")
    print("\n f(x) = Gene1 + Gene2 + Gene3 -> f(x) > 0 means MALIGNANT")

    used = sorted(set().union(*(g.used_features() for g in model.genes)))
    print(f"\n Uses {len(used)} of {N_FEATURES} measurements:")
    for i in used:
        print(f" - {FEATURE_NAMES[i]}")

    for name, X, y in (("TRAIN", X_tr, y_tr), ("TEST", X_te, y_te)):
        tp, tn, fp, fn = confusion(y, model.predict(X))
        acc = (tp + tn) / len(y)
        se = tp / (tp + fn)
        sp = tn / (tn + fp)
        print(f"\n {name} set ({len(y)} patients)")
        print(f" accuracy {acc:6.2%}")
        print(f" sensitivity {se:6.2%} (malignant tumours caught)")
        print(f" specificity {sp:6.2%} (benign tumours correctly cleared)")
        print(f" confusion TP={tp} FN={fn} FP={fp} TN={tn}")

    print("\n Sample test predictions:")
    print(" patient f(x) predicted actual")
    scores = model.raw_output(X_te)
    lbl = {1: "malignant", 0: "benign"}
    for i in range(8):
        pred = int(scores[i] > 0)
        mark = "" if pred == y_te[i] else " <-- wrong"
        print(f" {i:5d} {scores[i]:8.3f} {lbl[pred]:>9} {lbl[y_te[i]]:>9}{mark}")


if __name__ == "__main__":
    print("GEP-RNC breast cancer classifier")
    print(f"chromosome: {N_GENES} genes x (head {HEAD_LEN} + tail {TAIL_LEN} + Dc {DC_LEN}), "
          f"{N_RNC} RNCs/gene | population {POP_SIZE} | {GENERATIONS} generations\n")
    best = evolve()
    report(best)
