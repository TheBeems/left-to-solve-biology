# Smaller conflict graphs for the minimum AND-network problem

TheBeems, with Codex, for [the AND-network problem](https://lefttosolve.com/biology/p/and-net-no-local-negative-cycle-no-fixed-point-min-dimension) at biology revision a84d25c5621c4f1c416613194da4408ccc15bc2b.

A smallest counterexample can be chosen so that its conflict graph has **minimum degree at least three**. There is also a kernel obstruction inside every source component of a directed relation on its conflicts. This gives a test for a four-clique with two designated edges, an odd hole or an odd antihole. Together with a strict neighborhood cover, the tests reduce the 33,252,294 order-eleven extension rows of woud420's supplement to **7,376,568** before searching for the signed arcs. Repetitions are included on both sides. There is no new interval claim. The extension search still needs to check the surviving rows to decide dimension eleven.

This research note builds on [woud420's candidate, desk #3072](https://github.com/woud420/left-to-solve-biology/tree/c99ff3240c0c5f7c28c26b3f62ca809193f412fd/evidence/and-net-no-local-negative-cycle-no-fixed-point-min-dimension/woud420-4) and [desk #3333](https://lefttosolve.com/biology/p/and-net-no-local-negative-cycle-no-fixed-point-min-dimension). The former gives a bounded calculation of [11,12] and reports a separate C++ exclusion at eleven. The latter simplifies the reduction to six positive senders. See also [#246](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/246) on normalization. Here the finite computation measures the new restrictions. It neither needs nor verifies the reported final exclusion.

## Setting and background lemmas

Choose a network of least order with no fixed point and no local negative cycle, then minimize the total number of arcs. Such networks exist by [Ruet](https://arxiv.org/abs/1512.01573). A literal gives a signed arc, active exactly when every other literal of its row holds. In a cycle call those other literals side literals. A cycle can be realized locally exactly when the side requirements are consistent. A local negative closed walk would contain a local negative cycle by splitting at repeated vertices.

Here are the facts used from §§1–3 of #3072 and #3333, including the arguments for clarity.

* Constant coordinates can be pinned and removed, also allowing a constant zero arising during restriction. Consequently a proper nonempty coordinate face cannot be invariant. Clamping any nonempty set leaves a system admitting a fixed point on the free rows, by minimality and restriction of local graphs. Positive cycles would make the face with those bits zero invariant. A negative loop could be activated. The all-positive arcs thus define a strict ancestor order. A sink has no positive outgoing arc and a root has no positive incoming arc.
* Unary rows cannot form a cycle. Its sign would have to be positive since its arcs are always active, so one could fix the cycle consistently. In parent-first order complement unary coordinates where necessary so their defining literals become positive. This conjugation preserves the AND form, arc count and local cycle signs. In particular every root has at least two negative inputs.
* Every coordinate has a negative use. Otherwise substitute its defining conjunction into its users, merging repetitions and allowing contradictory rows to become zero. A local cycle after substitution lifts at the same state extended with the removed bit one. A remaining input already used directly lifts directly, and one introduced only through substitution lifts via the removed vertex, since all other required literals hold. Signs agree and fixed points extend. This contradicts minimality.
* At least six variables have positive uses in nonunary rows. If at most five, retain them in a set R of five variables. On fixing R, even the union of the local graphs on that subcube has no negative cycle. Indeed a conflict in the side requirements of a cycle must include a positive side literal, whose variable was fixed. This union property survives elimination of any v outside R. For remaining assignment p set t(p)=f_v(p,0), a solution of the v equation since a negative loop is absent. Use the reduced rows g_i(p)=f_i(p,t(p)). For a flip j from p to p' interpolate the two outputs through f_i(p,t(p')). Any change lifts either directly at (p,t(p')) or along j to v at (p,0) then v to i at (p,t(p)), with the same sign. Both witnessing states have the original R assignment, even when j belongs to R. A negative closed walk in the original union is impossible. Repeat down to the [five-variable theorem of Tonello, Farcot and Chaouiya](https://arxiv.org/abs/1803.02095). Its fixed point lifts, a contradiction. This uses the published small-dimension result also assumed in the problem.
* Let L(x) consist of x and its strict positive ancestors. There is no inhibition inside L(x). Clamp x to zero and solve the other rows. Row x must give one, so all its strict positive ancestors are one and all rows in L(x) give one. No such ancestor can inhibit another member, and an inhibition from x itself would close a locally active negative cycle. Say x attacks y if a member of L(x) inhibits a member of L(y). Let N be the simple graph joining x,y if either attacks the other. Write N(x) for open neighborhoods. If p is below x, then N(p) is contained in N(x).
* At a maximal independent set S of N, its members and all their ancestors are true in the indicator assignment and their rows give one. For each sink s there exists such an S where s is the only outside row giving one. Indeed clamp s to zero and take a solution on the other rows. The true set is independent. Every other zero vertex has a neighbor in it, by tracing false positive inputs back to an inhibitor. The trace cannot reach s because it is a sink. If s has no neighbor in the true set, turn it on. No true row turns off and no other zero row turns on, a contradiction. This proves maximality.

Write U(x) for x and all its positive descendants. Use the full relation D of §2 of #3072. A pair x D y means that x attacks y, y does not attack x and no strict ancestor of x neighbors y. It forces a negative arc directly from x into L(y). For a sink witness S as above all neighbors of s in S are in D(s), the set of its outgoing D neighbors. Indeed all strict ancestors of s are in S and no member of S attacks s.

A conflict x,z is primitive if no strict ancestor of either endpoint neighbors the other. It then requires a direct inhibition. Directed triangles in D are impossible. Expand each edge into a negative step and a positive path to its target. A conflict among the side literals needs a positive side variable p strictly below one of the three heads and inhibiting in another head's ancestor set. Inhibition towards its D successor is excluded by the strict ancestor condition, and towards its predecessor by asymmetry of attack on that pair. The expanded walk would therefore be locally negative. The same reasoning proves the two-step rule. If x D y D z and x,z are a primitive conflict, a direct inhibition z to x would close such a walk, since primitivity excludes side conflicts across that pair. Hence x D z.

## All independent sets require a directed witness

For **every nonempty independent set** T of N there is a vertex x with

    ∅ ≠ N(x) ∩ T ⊆ D(x).

Indeed L(T), the union of the L(t), is independent, contains T, and has
the same open neighborhood as T by neighborhood inclusion. If T attacks
every neighbor, clamp L(T) to one and N(T) to zero. Every row in L(T)
has all its positive inputs on and every inhibitor off. For each y in
N(T) there is an inhibition by L(T) into a positive ancestor of y or y
itself. Every vertex of the subsequent positive path is in N(T) and is
clamped to zero. The first row is inhibited and every later row has a
zero positive input. Thus this face is invariant, a contradiction.
Take an unattacked neighbor of T and descend to a minimal positive
ancestor x that still neighbors T. No member of T attacks x, since an
attack would extend to the original neighbor. Every conflict with T is
therefore outgoing, and no strict ancestor of x has such a conflict.
This proves the assertion.

In particular every vertex has an incoming D pair. If C is a source
strongly connected component of D, every nonempty independent subset
of C has such a witness inside C. Consequently C has at least four
vertices, since D has no loops, opposite pairs or directed triangles.
During search, for each T include only x in N(T) for which adding every pair
x → (N(x) ∩ T) is feasible. A unique choice forces those pairs.
One can first test singletons, then small T or subsets of particular
maximal independent sets. The extra conditions need no new witnesses
of uniqueness except those already required by §2.

## Strict neighborhoods and a cover of the senders

Let M be the set of vertices whose open neighborhoods are maximal under
**strict inclusion**, retaining every copy of a repeated neighborhood.
Every vertex in M is a sink of the positive order. Indeed every nonsink
h lies below some sink s. The sink has a witness S_s where it alone is enabled outside the set,
a maximal independent set, with at least one q in S_s adjacent to s.
Every strict ancestor of s is in S_s and hence nonadjacent to q. Thus
N(h) is a proper subset of N(s), even when some intermediate steps
preserve the neighborhood. In particular at order eleven |M| ≤ 5 by
the six-sender bound. Use this test on the full extension. Deleting a
vertex can turn a strict inclusion into equality, so the weaker parent
filter in #3072 should be retained.

For a fixed choice Z of sinks containing M, put X = V ∖ Z.
Choose for each s in Z a maximal independent witness S_s avoiding s,
with all N(s) ∩ S_s directed outward from s. The witnesses are distinct.
The sets

    H(s,S_s) = { h in X ∩ S_s | N(h) ⊊ N(s) }

must cover X, since each sender has a sink above it. For pure coverage
one may keep only inclusion-maximal masks for each sink and iteratively
form unions, again retaining only maximal masks. This relaxation forgets
distinctness of witnesses, so failure suffices for rejection. If avoiding
independent-set enumeration, replace S_s by a single q in N(s) and the
condition h in S_s by h outside N(q). Once some D edges are mandatory,
also exclude h whenever N(h) meets D(s) or D(h) meets the incoming
D-neighbors of s, as in #3072 §4.

## Arc minimality, sink orientations and minimum degree three

Among counterexamples of least dimension minimize the **total** number
of arcs. Unary normalization by conjugation preserves this count. Work
in the normalized network. Call an inhibitory source unguarded if it
has no positive outgoing arc into a nonunary row. Every sink is unguarded.

Delete any selection of negative arcs from unguarded sources. No local
negative cycle is created. Indeed, for a cycle of remaining arcs, all
side literals required before deletion can be restored by setting the
bits of the deleted sources to zero. No positive side literal can use
such a bit, since every positive use is in a unary row and its sole
input must be the predecessor when the row occurs on the cycle. This
argument works for all deleted sources simultaneously.

If for each deleted edge x → y at least one negative arc crossing
between L(x) and L(y), in either direction, survives all the deletions,
no fixed point can be created either. A new fixed point would have to
set both endpoints of some deleted arc to one, since only a zero-to-one
change in that target row could have occurred. All positive ancestors
of those endpoints would then also have to be one, contradicting the
surviving negative arc. Positive arcs are unchanged. This check is
necessary **after** the whole set of deletions, since two removed arcs
cannot justify each other's deletion.

In particular, each negative arc from an unguarded source is the
**only** negative arc between the two ancestor sets. Otherwise just
delete that arc, contradicting minimality of the arc count. It follows
that every such arc gives a primitive D pair. Every primitive conflict
incident to at least one sink is oriented in exactly one direction and
belongs to D, since a bidirectional pair would violate this property
and primitivity requires a direct arc.

**Minimum-degree lemma.** Every vertex of N has degree at least three.
It suffices by neighborhood inclusion to prove this for a positive root
h. It has at least two negative inputs by unary normalization. If its
neighbors were precisely q and s, both q → h and s → h would be
negative arcs. There must also be a negative use of h by §1 of #3072,
say h → q. Because of that reverse arc, q cannot be a sink by the
preceding lemma. A positive sink above q must be adjacent to h by
neighborhood inclusion, so this sink is necessarily s. But then the
negative arc s → h has the other crossing arc q → h, contradicting
the sink property again. This proves the claim. Consequently an order
eleven extension needs minimum degree three, and the order ten parent
must have minimum degree at least two.

**Degree-three sinks.** If h is a sink of degree three then every
neighbor of h is a sink. Indeed, h has no strict positive ancestor by
the minimum-degree lemma and the strict inclusion into any sink. Its
three neighbors must supply two different negative inputs and a
negative user distinct from both, since a sink cannot participate in
a direct bidirectional pair. If a neighbor q is a nonsink, choose a
sink s above q. Then s also neighbors h, and the conflict h,s is
nonprimitive because q already neighbors h. Neither s → h nor h → s
is a possible raw arc, since both sources are sinks. This leaves only
two possible incident neighbors for three distinct uses, impossible.
In particular a vertex of degree three with no strictly larger
neighborhood forces itself and all three of its neighbors into Z.

More generally, for a positive root h, each sink s with a strict
ancestor neighboring h is unavailable as a direct inhibitor of h.
After removing these sinks from N(h), at least two neighbors must
remain, or three if h is also a sink. The degree-three conclusion
is the extremal case of this count.

**Common sink for a small neighborhood.** Even if h is a nonsink of
degree three, all nonsinks in N(h) must lie strictly below a *single*
sink s in N(h). Descend from h to a positive root p. By minimum degree
and inclusion N(p) = N(h). Each nonsink q in this neighborhood has a
sink above it in the same neighborhood. Each such sink is unavailable
as an inhibitor of p, and at most one neighbor is unavailable because
p requires two inputs. Hence, for fixed sink set Z, whenever N(h) ∖ Z
is nonempty there must be an s in N(h) ∩ Z with N(q) ⊊ N(s) for
every q in N(h) ∖ Z. In fact each of these q has s as its **only**
positive descendant sink anywhere in the graph. Thus two overlapping
degree-three neighborhoods sharing a nonsink must choose the same s.
This last test can be implemented by merging all shared nonsinks and
intersecting the allowed sink masks in each resulting class.

## Clamping a positive upper set

For any vertex v, put W = V ∖ U(v). There must be a maximal independent
set S of N[W] such that S attacks every vertex of W ∖ S and does not
attack v. Clamp U(v) to zero and take a solution on W. The true set S
is ancestor-closed and independent. For a false row of W follow false
positive inputs to an inhibition by S, staying in W because W is
ancestor-closed. Thus S attacks every missing vertex in W. If S attacked
v, all of U(v) would also be off as required, yielding a fixed point.
In fact every strict ancestor of v is in S by the preceding argument.
If S meets N(v), S is maximal in the whole graph and v is uniquely
enabled there. Otherwise extend S together with v to a maximal
independent T. All rows in W ∖ S are still blocked by S or a missing
ancestor in W ∖ S, so all enabled outside vertices lie strictly above v.

## A graph test from kernels

Use the full D relation of the preceding argument. Form a digraph J on the conflict graph N. Keep just x → y for every x D y and both directions for every other conflict. A kernel here means an independent set K such that each outside vertex sends an arc into K. Apply the independent-set witness lemma to K. Its witness has only outgoing D pairs towards K, so K fails to send an arc to the witness. Thus the **reverse** of J has no kernel.

More locally, take any source strong component C of D. Every witness to an independent subset of C has an outgoing D edge into C and therefore lies in C. The same kernel obstruction applies on C. This uses witnesses for nonmaximal independent sets, too.

If N[C] is perfect, the [Boros–Gurvich kernel theorem](https://doi.org/10.1016/0012-365X(95)00096-F) applied to the reverse of J on C gives a clique with no kernel. On a clique this says that each vertex has an incoming D arc from the clique (a singleton would otherwise send an arc in J to all others). Hence D contains a directed cycle inside a clique. Choose a shortest such cycle. Its length is at least four because D is asymmetric and has no directed triangle by §3 of #3072. There is no D chord in either direction since either one would shorten the cycle.

For every two consecutive steps x D y D z of this cycle, the chord x,z is nonprimitive by the primitive two-step rule of §3. Hence either there is a strict positive ancestor p of x adjacent to z, or one of z adjacent to x. In the first case N(p) is a proper subset of N(x) because p misses the successor of x. The other case is symmetric using the successor of z. Such an ancestor lies outside the clique, since it is nonadjacent to its descendant.

Every vertex of the cycle has degree at least four in the full graph. Only length four needs proof. If x has degree three, all its neighbors lie in the clique. A strict ancestor of x would have the same neighborhood by the minimum-degree lemma, precluding the outgoing D edge. An ancestor of opposite vertex z cannot neighbor x, either, since all its neighbors are in the clique and an ancestor of z is nonadjacent to z. This rules out the required nonprimitive chord x,z.

If N[C] is imperfect, the [strong perfect graph theorem](https://doi.org/10.4007/annals.2006.164.51) gives an induced odd hole or odd antihole of length at least five. This yields a test involving only N. In the full graph at least one of the following must occur.

1. An induced odd cycle of length at least five in N or its complement.
2. A four-clique all of whose vertices have degree at least four, with a matching of two edges each having a strict-neighborhood witness as above. Indeed, take the first four consecutive vertices of the directed clique cycle and the two pairs at distance two along this path.

The alternatives need not be exclusive. In the first alternative the cycle in N need not be directed in D. Neither condition is sufficient for a network to exist.

## What the filters save at order eleven

This replay counts extension rows in the convention of §5 and the supplement of #3072. There are 12,005,168 unlabeled order-ten parents from that source. Generate extensions by adjoining a minimum-degree vertex. Among the minimum-degree vertices choose the deleted one with **largest** sum of 16 raised to its neighbors' degrees. This breaks some ties and may leave repeated representatives. In the parent, if the deleted degree is k, every degree is at least k−1, and all degree k−1 vertices must be adjacent to the added vertex. The graph must be connected. Otherwise negative arcs cannot cross components, and positive arcs have endpoints sharing a neighbor by neighborhood inclusion and the degree bound. The system would split into smaller ones with fixed points.

The old sender screen allows equal neighborhoods in ascending index order, which is permissible by permuting twins. It needs six senders on eleven vertices and five on the parent. To see the parent condition directly for our minimal network, every sender lies strictly below a sink with strictly larger neighborhood. No such receiving sink can be the deleted minimum-degree vertex. At least five senders survive with inclusions intact, possibly turned to equality. The tie order can put the designated sinks last within tied classes. This changes no adjacency.

For each full extension we apply the following tests in order.

| Required | Rows remaining |
|---|---:|
| Original connected extension screen of #3072 | 33,252,294 |
| Minimum degree at least three | 16,850,605 |
| At least six vertices with strictly larger neighborhoods available | 14,095,622 |
| Six senders assigned to sinks with a private neighbor each | 7,764,320 |
| Kernel test | 7,376,568 |

For the assignment test choose six senders and designate all remaining vertices as possible sinks. Each chosen p must be assigned to an s with N(p) strictly contained in N(s). The union of the neighborhoods assigned to s must leave at least one member of N(s) unused. This relaxed test remains necessary even with more than six true senders. Simply retain any six and their assignments to true sinks. Newly designated sinks receive no assignments and have nonempty neighborhoods. The stronger conditions on actual sinks and their degrees above are available for later search with a fixed set of sinks. They are **not** imposed on these extra designated sinks.

For the kernel test, 6,943,528 of the 7,764,320 rows pass the four-clique alternative. Among the rest 433,040 have an induced odd hole. No further row passes the odd antihole test, leaving 387,752 rejections. An independent implementation used direct choices of private neighbors for the sink cover. The intermediate sequence of 7,764,320 rows agreed byte for byte. Its SHA-256 is 48665a3ea6854fa84d024efa15e079d73756f70f92cde3826398528b0e7e9288 with the encoding below.

The remaining graph count is too large for the existing Python orientation search in the ten-minute budget. A natural next step is to impose all-independent-set witnesses while propagating primitive arcs from sinks. The counts above concern candidate conflict graphs only.

## Reproduction

The first block is a driver for the unmodified [generator in #3072](https://raw.githubusercontent.com/woud420/left-to-solve-biology/c99ff3240c0c5f7c28c26b3f62ca809193f412fd/evidence/and-net-no-local-negative-cycle-no-fixed-point-min-dimension/woud420-4/run.py). Read that revision and save it as and4.py alongside parents.py. The second block is a C++20 filter adapted from the extension convention in the same supplement, with the sender assignment and kernel tests derived above. It is an offline research replay outside the certified Python contract. Use a little-endian machine with Python 3.12 and NumPy 2.2.6. No compiled artifact is required as input.

    python3 -I parents.py parents.bin
    g++ -O3 -std=c++20 filters.cpp -o filters
    ./filters < parents.bin

The program prints the first three counts in the table, then the four bins for clique, hole, antihole and rejection. To reproduce the intermediate hash, take each row passing the assignment test in loop order. Write one unsigned little-endian 64-bit word with the new adjacency mask in bits 0–9, parent code in bits 10–54, and bit 55 equal to the result of the same relaxed assignment test with seven senders. Set all higher bits to zero. This last flag is for cross-checking only. The driver checks the parent hash before writing its output.

The clique routine marks a pair if one endpoint has a strictly lower neighbor set represented by a vertex adjacent to the other endpoint. It seeks two such disjoint pairs in a clique on four vertices of degree at least four. The cycle search fixes the least vertex and a chordless three-vertex prefix, then extends paths while excluding neighbors of earlier interior vertices. A new endpoint adjacent to the start must close the path immediately. Only odd lengths at least five are accepted.

### parents.py

~~~python
import hashlib
import sys
import time
from pathlib import Path
from runpy import run_path


def main():
    proof = run_path(str(Path(__file__).with_name("and4.py")))
    np = proof["np"]
    graphs = np.zeros((1, 1), np.uint16)
    components = {}
    started = time.monotonic()
    for order in range(1, 11):
        total, components[order] = proof["class_counts"](order, components)
        if order > 1:
            labels = proof["canonical"](graphs)
            if len(labels) != total:
                raise ArithmeticError(f"wrong number of graphs at order {order}")
            if order < 10:
                graphs = proof["unpack"](order, labels)
        print(order, total, round(time.monotonic() - started, 2), flush=True)
    data = labels.astype("<u8").tobytes()
    digest = hashlib.sha256(data).hexdigest()
    print(digest, flush=True)
    if digest != "2067d1d9ae4832631347c713ddcee435e1256392cb02b0d47b4a1a6ca6e850ef":
        raise ArithmeticError("parent rows differ from #3072")
    Path(sys.argv[1]).write_bytes(data)


if __name__ == "__main__":
    main()
~~~

### filters.cpp

~~~cpp
#include <array>
#include <algorithm>
#include <bit>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string_view>
#include <vector>

using Mask = unsigned;
using Graph = std::array<Mask, 12>;
using Word = std::uint64_t;

constexpr Mask bit(int i) { return 1U << i; }
int take(Mask& vertices) {
    int i = std::countr_zero(vertices);
    vertices &= vertices - 1;
    return i;
}

Mask sources(int n, const Graph& g, Graph& strict_targets) {
    Mask possible = 0;
    const Mask all = bit(n) - 1;
    for (int p = 0; p < n; ++p) {
        for (Mask vertices = all & ~(g[p] | bit(p)); vertices;) {
            int s = take(vertices);
            if (g[p] & ~g[s]) continue;
            if (g[p] != g[s]) strict_targets[p] |= bit(s);
            if (g[p] != g[s] || p < s) possible |= bit(p);
        }
    }
    return possible;
}
using namespace std;
constexpr unsigned full=(1u<<11)-1;
constexpr unsigned b(int x){return 1u<<x;}
int nextv(unsigned &s){int v=countr_zero(s);s&=s-1;return v;}
bool extend(const Graph&g,int first,int last,unsigned pool,int count){
 // Only the last and the first path vertex may meet the next vertex.
 for(unsigned link=pool&g[last];link;){
  int y=nextv(link);
  if(g[first]&b(y)){if(count>=4&&!(count&1))return true;}
  else if(extend(g,first,y,pool&~(g[last]|b(y)),count+1))return true;
 }
 return false;
}
bool hole(const Graph&g){
 for(int i=0;i<7;++i){
  unsigned higher=full&~(b(i+1)-1);
  // First steps i, j, k with k nonadjacent to i.
  for(unsigned js=g[i]&higher;js;){
   int j=nextv(js);
   for(unsigned ks=g[j]&higher&~g[i];ks;){
    int k=nextv(ks);
    if(extend(g,i,k,higher&~(g[j]|b(j)|b(k)),3))return true;
   }
  }
 }
 return false;
}
bool clique(const Graph&g){
 unsigned high=0;Graph sub{},w{};
 for(int x=0;x<11;++x){
  if(popcount(g[x])>=4) high|=b(x);
  for(unsigned scan=full&~(g[x]|b(x));scan;){
   int p=nextv(scan);
   if(g[p]!=g[x] && !(g[p]&~g[x])) sub[x]|=g[p];
  }
 }
 for(unsigned xx=high;xx;){
  int x=nextv(xx);
  for(unsigned zz=g[x]&xx;zz;){
   int z=nextv(zz);
   if((sub[x]&b(z))||(sub[z]&b(x))){w[x]|=b(z);w[z]|=b(x);}
  }
 }
 for(unsigned xx=high;xx;){
  int x=nextv(xx);
  for(unsigned zz=w[x]&xx;zz;){
   int z=nextv(zz);
   for(unsigned ys=g[x]&g[z]&xx;ys;){
    int y=nextv(ys);
    if(ys&w[y])return true;
   }
  }
 }
 return false;
}
int classify(Graph g){
 if(clique(g))return 0;
 if(hole(g))return 1;
 for(int i=0;i<11;++i)g[i]^=full^b(i);
 return hole(g)?2:3;
}

bool assign(Mask pending,const Graph &options,const Graph &g,Graph &priv){
 if(!pending)return true;
 int p=take(pending);
 for(Mask z=options[p];z;){
  int i=take(z);
  Mask saved=priv[i];
  priv[i]&=~g[p];
  if(priv[i]&&assign(pending,options,g,priv))return true;
  priv[i]=saved;
 }
 return false;
}
bool allow(Mask strict,const Graph &targets,const Graph &g){
 if(popcount(strict)<6)return false;
 for(Mask chosen=strict;chosen;chosen=(chosen-1)&strict){
  if(popcount(chosen)!=6)continue;
  Graph options{},priv=g;
  bool ok=true;
  for(Mask ps=chosen;ps;){
   int p=take(ps);
   options[p]=targets[p]&~chosen;
   if(!options[p]){ok=false;break;}
  }
  if(ok&&assign(chosen,options,g,priv))return true;
 }
 return false;
}
Word baseline=0, mindeg=0, proper=0, bins[4]={};
constexpr Mask full11 = bit(11) - 1;
std::array<std::vector<Mask>, 11> by_size;

Word good_parents = 0;
unsigned minimum_degree = 2;



void extend(Word label) {
    Graph parent = {};
    Word code = label;
    for (int i = 9; i >= 0; --i) {
        for (int j = i - 1; j >= 0; --j, code >>= 1) {
            if (!(code & 1)) continue;
            parent[i] |= bit(j);
            parent[j] |= bit(i);
        }
    }
    Graph degree = {};
    unsigned minimum = 10;
    for (int i = 0; i < 10; ++i) {
        degree[i] = std::popcount(parent[i]);
        if (degree[i] < minimum) minimum = degree[i];
    }
    Graph unused = {};
    if (minimum + 1 < minimum_degree || std::popcount(sources(10, parent, unused)) < 5) return;
    ++good_parents;
    Mask required = 0;
    for (int i = 0; i < 10; ++i) if (degree[i] == minimum) required |= bit(i);
    for (unsigned k = minimum_degree; k <= minimum + 1; ++k) {
        for (Mask sub : by_size[k]) {
            if (k > minimum && (required & ~sub)) continue;
            Graph g = parent;
            Graph d = degree;
            g[10] = sub;
            d[10] = k;
            for (Mask scan = sub; scan;) {
                int i = take(scan);
                g[i] |= bit(10);
                ++d[i];
            }
            auto signature = [&](int i) {
                Word result = 0;
                for (Mask scan = g[i]; scan;) result += Word{1} << (4 * d[take(scan)]);
                return result;
            };
            Word new_signature = signature(10);
            bool canonical = true;
            for (int i = 0; i < 10; ++i) {
                if (d[i] == k && signature(i) > new_signature) {
                    canonical = false;
                    break;
                }
            }
            if (!canonical) continue;
            Graph targets = {};
            int base = std::popcount(sources(11, g, targets));
            if (base < 6) continue;
            Mask reached = 1;
            for (Mask pending = reached; pending;) {
                Mask fresh = g[take(pending)] & ~reached;
                reached |= fresh;
                pending |= fresh;
            }
            if (reached != full11) continue;
            Mask strict = 0;
            for (int i = 0; i < 11; ++i) if (targets[i]) strict |= bit(i);
            ++baseline;
            if(k<3)continue;
            ++mindeg;
            if(popcount(strict)<6)continue;
            ++proper;
            if(allow(strict,targets,g))++bins[classify(g)];
        }
    }
}
int main(){
 static_assert(endian::native==endian::little);
 for(Mask sub=0;sub<bit(10);++sub)by_size[popcount(sub)].push_back(sub);
 Word seen=0,label;
 while(fread(&label,8,1,stdin)==1){
   if(label>>45)return 2;
   extend(label);++seen;
 }
 if(ferror(stdin)||seen!=12005168||good_parents!=1453051)return 3;
 cout<<baseline<<" "<<mindeg<<" "<<proper<<endl;
 for(auto k:bins)cout<<k<<" ";
 cout<<endl;
}
~~~
