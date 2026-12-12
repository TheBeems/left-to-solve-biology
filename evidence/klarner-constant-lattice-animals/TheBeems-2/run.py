"""Packed connectivity states for a bottom-to-top lattice strip scan."""

import numpy as np


_U = np.uint64
_LOW = _U(0x1111111111111111)
_REJECT = _U(2**64 - 1)
_END = _U(2**64 - 2)
_CHUNK = 131072
_FIRST = np.zeros(67, dtype=np.uint64)
_residues = [pow(16, row, 67) for row in range(16)]
if len(set(_residues)) != 16 or 0 in _residues:
    raise ArithmeticError("ambiguous first-row lookup")
_FIRST[_residues] = np.arange(16, dtype=np.uint64)


def _same(words, label):
    """Mark the low bit of each nibble with the given label."""
    difference = words ^ (_LOW * label)
    pairs = difference | (difference >> _U(1))
    return _LOW & ~(pairs | (pairs >> _U(2)))


def _forget(rest, label, continued=False):
    """Repair the label after deleting frontier sites, or record closure."""
    matches = _same(rest, label)
    first = np.maximum(_U(1), _FIRST[(matches & (_U(0) - matches)) % _U(67)])
    relabeled = rest ^ (matches * (label ^ first))
    closed = np.where((rest != 0) | continued, _REJECT, _END)
    return np.where(label == 0, rest, np.where(matches == 0, closed, relabeled))


def _cell(words, row, occupied):
    shift = _U(4 * row)
    field = _U(15) << shift
    left = (words >> shift) & _U(15)
    if not occupied:
        return _forget(words & ~field, left)
    below = (words >> _U(4 * (row - 1))) & _U(15)
    small = np.minimum(left, below)
    large = np.maximum(left, below)
    merged = words ^ (_same(words, large) * (large ^ small))
    joined = np.where(small != 0, merged, words)
    label = np.where(small != 0, small, np.where(large != 0, large, _U(row)))
    return (joined & ~field) | (label << shift)


def _update(words, width, layer, choice):
    if layer == 0:
        pair = _U((choice & 1) | ((choice & 2) << 3))
        old_pair = words & _U(255)
        removed = (old_pair != 0) & ((old_pair & pair) == 0)
        result = _forget(words & ~_U(255), removed.astype(np.uint64), pair != 0)
        return np.where(result < _END, result | pair, result)
    if layer < width - 3:
        return _cell(words, layer + 1, choice != 0)

    middle = _cell(words, width - 2, (choice & 2) != 0)
    result = _cell(middle, width - 1, (choice & 1) != 0)
    result[middle == _REJECT] = _REJECT
    result[middle == _END] = _REJECT if choice & 1 else _END
    if choice == 0:
        result[words == 0] = _REJECT
    return result


def _partitions(run_count):
    """Enumerate noncrossing partitions as indices of first runs."""
    def visit(prefix, exposed):
        if len(prefix) == run_count:
            yield prefix
            return
        fresh = len(prefix)
        yield from visit(prefix + (fresh,), exposed + (fresh,))
        for i, first_run in enumerate(exposed):
            yield from visit(prefix + (first_run,), exposed[:i + 1])

    return np.array(list(visit((), ())), dtype=np.intp)


def _initial(width):
    # Consecutive occupied sites form a run. At the column boundary, all
    # runs in one component constitute one block of a noncrossing partition.
    groups = [[] for _ in range((width + 1) // 2 + 1)]
    for occupancy in range(1, 1 << width):
        starts = []
        fields = []
        while occupancy:
            row = (occupancy & -occupancy).bit_length() - 1
            tail = occupancy >> row
            length = ((tail + 1) & ~tail).bit_length() - 1
            starts.append(max(1, row))
            fields.append(((1 << (4 * length)) - 1) // 15 << (4 * row))
            occupancy ^= ((1 << length) - 1) << row
        groups[len(starts)].append((starts, fields))

    sections = [np.zeros(1, dtype=np.uint64)]
    for run_count, group in enumerate(groups[1:], 1):
        packed = np.asarray(group, dtype=np.uint64)
        starts, fields = packed[:, 0], packed[:, 1]
        blocks = _partitions(run_count)
        words = np.zeros((len(group), len(blocks)), dtype=np.uint64)
        for run in range(run_count):
            words |= starts[:, blocks[:, run]] * fields[:, run, None]
        sections.append(words.ravel())
    initial = np.concatenate(sections)
    initial.sort()
    return initial


def _image_set(images):
    words = images.flatten()
    words.sort()
    words = words[:np.searchsorted(words, _END)]
    distinct = np.ones(len(words), dtype=np.bool_)
    distinct[1:] = words[1:] != words[:-1]
    return words[distinct]


def _indices(images, new):
    indices = np.full(len(images), -2, dtype=np.int32)
    for start in range(0, len(images), _CHUNK):
        words = images[start:start + _CHUNK]
        active = words < _END
        keys = words[active]
        targets = np.searchsorted(new, keys)
        if np.any(targets >= len(new)) or np.any(new[targets] != keys):
            raise ValueError(f"unlisted frontier in source chunk starting at {start}")
        chunk = indices[start:start + _CHUNK]
        chunk[active] = targets
        chunk[words == _END] = -1
    return indices


def geometry(W):
    """Yield (old, new, arcs) at each layer in one width-W cycle.

    The word arrays are sorted uint64. For each occupancy option, its int32
    array gives the destination index at each source, or -1 / -2 for
    termination / rejection. On either seam pair the option is s + 2*p.
    """
    if not 4 <= W <= 16:
        raise ValueError("the packed strip width must be between 4 and 16")
    initial = old = _initial(W)
    for layer in range(W - 2):
        pair = layer in (0, W - 3)
        images = np.empty((4 if pair else 2, len(old)), dtype=np.uint64)
        for choice, image in enumerate(images):
            for start in range(0, len(old), _CHUNK):
                stop = start + _CHUNK
                image[start:stop] = _update(old[start:stop], W, layer, choice)
        new = initial if layer == W - 3 else _image_set(images)
        if len(new) > np.iinfo(np.int32).max:
            raise OverflowError("frontier count exceeds signed index range")
        arcs = [_indices(image, new) for image in images]
        del images, image
        yield old, new, arcs
        old = new

# New implementation of the reflected strip method from woud420, desk #3485.
# See README.md for the two perimeter estimates and all attributions.
from fractions import Fraction as R
from math import prod

W = 15
row = [213100, 233800, 240500, 243700, 245300, 245900, 246200]
z = [R(1)] + [R(row[min(i, W-1-i)-1], 10**6) for i in range(1,W-1)] + [R(1)]
b = R(267050, 10**6)
a, g, e = R('1.414'), R('.333'), R('.382')
pr = list(map(R, ['1','.757','.779','.888','.946','.836']))
un = [R(1),pr[5],pr[5],*pr[3:]]
unit = 2**43
bits = 25
chunk = 250000

def require(test):
    if not test:
        raise ArithmeticError('certificate failed')

def coefficient(f):
    require(isinstance(f, R) and 0 <= f <= 2)
    return -((-f.numerator << bits)//f.denominator)

def times(v, w):
    if type(w) is int and w == 1 << bits:
        return v
    mask = (1 << bits)-1
    return (v >> bits)*w + (((v & mask)*w + mask) >> bits)

def blocks(n):
    for i in range(0,n,chunk):
        yield slice(i, min(n,i+chunk))

def safe(vec, scatter=False):
    require(vec.dtype == np.int64 and vec.min() >= 0 and vec.max() < 2**58)
    if scatter:
        mass = len(vec) + sum(int((vec[h] >> 23).sum()) for h in blocks(len(vec)))
        require(mass < 1 << 37)

# A history is 0 for no recent run, 1 or 2 for a short gap,
# 3 or 4 for an occupied site of run length one or more than one.
def layout(words):
    lo = (3 - ((words & 15) > 0).astype(np.int8))
    hi = (3 - ((words >> (4*W-4)) > 0).astype(np.int8))
    width = lo*hi
    n = int(width.sum())
    require(n < 2**26)
    base = width.cumsum(dtype=np.int32)-width
    return lo,hi,width,n,base

def pair_lookup():
    # Key is 10 * previous adjacent bit + twice the history + new adjacent bit.
    values, codes = [], []
    for oldbit in range(2):
        for history in range(5):
            for newbit in range(2):
                closed = oldbit + 2*newbit if history == 2 else 0
                codes.append(2+closed if closed else 0)
                begin = [a,a*pr[1]*un[1],a*pr[2]*un[2],g,e][history]
                values.append((z[newbit]*pr[codes[-1]]**2,z[newbit]*begin))
    return values, np.array(codes,dtype=np.int8)

table, wide = pair_lookup()

def expand(j, source, target, arcs):
    lo,hi,width,n,start = layout(source)
    _,_,_,m,base = layout(target)
    ranks = np.arange(n,dtype=np.int32)-np.repeat(start,width)
    top = np.repeat(hi,width)
    bottom_digit = (ranks//top).astype(np.int8)
    top_digit = (ranks%top).astype(np.int8)
    live = np.flatnonzero((bottom_digit == 0) & np.repeat(lo==2,width)).astype(np.int32)
    hist = None
    if len(arcs)==4:
        hist = (bottom_digit if j==0 else top_digit) + 3*np.repeat((lo if j==0 else hi)==2,width)
        near = (source >> (4 if j==0 else 4*(W-2))) & 15
        key = hist*2 + 10*np.repeat((near!=0).astype(np.int8),width)
    data = []
    for choice,arc in enumerate(arcs):
        dest = np.repeat(base[arc],width)
        if len(arcs)==2:
            dest += ranks
            factor = z[j+1] if choice else R(1)
            fl, exact = float(factor),coefficient(factor)
        else:
            seam = choice%2
            updated = np.array([0,2,0,1,1] if not seam else [0,0,0,1,1],np.int8)[hist]
            dest += updated*top + top_digit if j==0 else bottom_digit*(3-seam)+updated
            weights = [entry[seam] for entry in table]
            fl = np.array(weights,float)
            exact = np.array(list(map(coefficient,weights)),np.int64)
        outside = np.repeat(arc<0,width)
        dest[outside] = m-1-np.repeat(arc,width)[outside]
        require(dest.min()>=0 and dest.max()<=m+1)
        data.append((dest,fl,exact, None if len(arcs)==2 else key+choice//2))
    return n,m,data,hist,live

def build_strip():
    path = []
    for j,(old,new,arcs) in enumerate(geometry(W)):
        require(old[0]==0 and new[0]==0)
        path.append(expand(j,old,new,arcs))
    print("Layer sizes", [t[0] for t in path],flush=True)
    return path

# All vectors have two extra slots for termination and rejection.
def apply(layer,x,forward,integer=True,choices=None):
    n,m,data,_,_ = layer
    if integer:
        safe(x,forward)
    if not forward:
        x[m] = unit if integer else 1.
        x[m+1] = 0
    size = n if not forward else m
    y = np.zeros(size+2,dtype=x.dtype)
    for k in (range(len(data)) if choices is None else choices):
        index,fl,exact,key = data[k]
        param = exact if integer else fl
        for sl in blocks(n):
            links = index[sl]
            w = param if key is None else param[key[sl]]
            v = x[sl] if forward else x[links]
            cost = times(v,w) if integer else v*w
            if forward:
                np.add.at(y,links,cost)
            else:
                y[sl] += cost
    y[size:] = 0
    return y

def dominate(path,forward,iterations=38):
    route = path if forward else [path[0]]+path[:0:-1]
    n = path[0][0 if forward else 1]
    x = np.zeros(n+2)
    totals = []
    for k in range(iterations):
        if k+1==iterations:
            prior = x
        for op in route:
            x = apply(op,x,forward,False)
        x[:n] *= 1.00008
        x[:n] += 1.5e-9 if forward else 2.e-10
        x[0] += int(forward)
        totals.append(x.sum())
    d0,d1 = np.diff(totals[-3:])
    guess = np.ceil(unit*(x+(x-prior)*(d1/(d0-d1)))).astype(np.int64)
    guess[n:] = 0
    safe(guess,forward)
    image = guess.copy()
    for op in route:
        image = apply(op,image,forward)
    require(image[0]<2**62)
    if forward:
        image[0] += unit
    slack = int((guess[:n]-image[:n]).min())
    print('Slack',forward,slack,flush=True)
    require(slack>=0)
    return guess


def mark_starts(path, x):
    n,m,data,hist,_ = path[0]
    active = path[1][4]
    reverse = np.full(m+2,-1,np.int32)
    reverse[active] = np.arange(len(active),dtype=np.int32)

    def start_columns(x,types):
        safe(x,True)
        result = np.zeros((types,len(active)),np.int64)
        for k in (1,3):
            dst = data[k][0]
            target = reverse[dst]
            keep = (hist<types) & (dst<m)
            require(target[keep].min(initial=0)>=0 and not (dst==m).any())
            factors = np.array([coefficient(pr[t]*z[k//2]) for t in range(types)],np.int64)
            kind = hist[keep]
            np.add.at(result,(kind,target[keep]),times(x[:n][keep],factors[kind]))
        return result

    start = np.zeros((6,len(active)),np.int64)
    all_wide,one,two = start_columns(x,3)
    start[5] = all_wide
    start[0] = all_wide + one + two
    start[3] = all_wide + two
    start[4] = all_wide + one
    for distance in (1,2,3):
        x = apply(path[0],x,True,choices=[0] if distance==1 else [0,2])
        for op in path[1:]:
            x = apply(op,x,True)
        require(x[0]<2**62)
        x[0] += unit
        if distance>=2:
            start[distance-1] = start_columns(x,1)[0]
    require(start.max()<2**59 and start.min()>=0)
    return start

def compatible(parent,child):
    if parent in [1,2]:
        return child==0 or (child>=3 and not ((child-2)&parent))
    if parent>=3 and child in [1,2]:
        return not ((parent-2)&child)
    return True

def mark_end(path, right, j):
    n,m,data,hist,_ = path[0]
    right[m:] = (unit,0)
    safe(right)
    allowed = np.array([compatible(j,h) for h in range(6)])
    for distance in (3,2,1):
        previous = distance-1 if distance>1 else 3
        y = np.zeros(n+2,np.int64)
        for opt,(links,_,_,key) in enumerate(data):
            if opt%2 and (distance==1 or not allowed[distance-1]):
                continue
            rate = z[opt//2]
            if opt%2:
                rate *= a*pr[distance-1]
            for sl in blocks(n):
                good = hist[sl]==previous
                if distance==3 and not opt%2:
                    good &= allowed[wide[key[sl]]]
                vec = right if opt%2 or distance==3 else remain
                y[sl] += good*times(vec[links[sl]],coefficient(rate))
        for op in path[:0:-1]:
            y = apply(op,y,False)
        safe(y)
        y[m:] = (unit,0)
        remain = y
    return remain[path[1][4]]

def marked_path(path):
    # Restrict to states with an occupied bottom cell and history 3.
    result = []
    for i,(n,m,data,_,rows) in enumerate(path):
        cols = path[(i+1)%len(path)][4]
        back = np.full(m+2,-1,np.int32)
        back[cols] = np.arange(len(cols),dtype=np.int32)
        back[m+1] = len(cols)+1
        moves = []
        for k,(links,fl,exact,key) in enumerate(data):
            if i==0:
                if k%2==0:
                    continue
                # 3 -> 4 in the ordinary graph. The marked run stays in 3.
                raw = links[rows].copy()
                valid = raw < m
                # Both options preserve the top bit. Distance between
                # bottom history ranks is the number of top histories.
                starts = np.flatnonzero(np.diff(rows,prepend=-100)>1)
                widths = np.diff(np.r_[starts,len(rows)])
                require(np.isin(widths,[2,3]).all())
                ht = np.repeat(widths,widths)
                raw[valid] -= ht[valid].astype(np.int32)
                exact = coefficient(z[k//2]*b/e)
                key = None
            else:
                raw = links[rows]
                if key is not None:
                    key = key[rows]
            reduced = back[raw]
            require(reduced.min()>=0)
            moves.append((reduced,None,exact,key))
        result.append((len(rows),len(cols),moves,None,None))
    return [result[0]]+result[:0:-1]

def scalar_products(A,v):
    # Base 2^20. Each dot product of digits has fewer than 2^23 terms.
    require(len(v)<2**23 and v.min()>=0 and v.max()<2**59)
    digits = [(v >> k)&1048575 for k in [0,20,40]]
    sums = [0]*6
    for shift in range(0,60,20):
        piece = (A >> shift)&1048575
        for j,d in enumerate(digits):
            for i,small in enumerate(piece @ d):
                sums[i] += int(small) << (shift+20*j)
    return sums

def evaluate(path):
    A = mark_starts(path,dominate(path,True))
    right = dominate(path,False)
    tails = [mark_end(path,right,j) for j in range(6)]
    print('Marked states',A.shape[1],flush=True)
    ops = marked_path(path)
    path.clear()
    rows = []
    for j,last in enumerate(tails):
        records = []
        for length in range(1,26):
            records.append(scalar_products(A,last))
            new = np.r_[last,np.int64(0),np.int64(0)]
            for op in ops:
                new = apply(op,new,False)
            if length>=2 and (new[:-2]<=last).all():
                break
            last = new[:-2]
        else:
            raise ArithmeticError('no tail bound')
        rows.append(records)
        print('Frozen suffix',j,len(records),flush=True)
    maxima = []
    for l in range(1,1+max(map(len,rows))):
        H = [r[min(l,len(r))-1] for r in rows]
        price = 2*unit**2*(a if l==1 else a*g/e)
        r,i,j = max((b*(H[j][i]+H[i][j])/(price*pr[i]*un[j]),i,j)
                    for i in range(6) for j in (0,3,4,5))
        print('Ratio',l,i,j,float(r),str(r))
        maxima.append(r)
    return maxima


def certify():
    # W=15 for the submission. W=16 is a separate high-memory experiment.
    beta,Q,upper = {15:(R('.26635228'),R('.969717'),"4.1729893"),
                    16:(R('.26641922'),R('.9919385'),"4.1678993")}[W]
    require(z==z[::-1] and un[1]==un[2]==un[5] and pr[3:]==un[3:])
    require(0<beta<=b and 0<Q<1)
    U = R(upper)
    p,q = 3957,2500
    s = R(6180339,10**7)
    require(2*s>=1 and s*s<=1-s)
    require(U**(16*q)*s**(10*q+11*p) > 2**(6*q+5*p))
    J = beta*prod(z)
    require(U**(4*(W-1)*q)*J**(4*q)>Q**p)
    ratios = evaluate(build_strip())
    require(all(v*(beta/b)**l<=Q for l,v in enumerate(ratios,1)))
    print('{"interval": ["4.00253", "'+upper+'"]}')

if __name__ == "__main__":
    certify()
