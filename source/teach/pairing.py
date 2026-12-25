"""Experiment 2. Shared four-exposure scene bank and matched pair schedules."""
import numpy as np
from .manifest import C, ROOT, IDS
from .render import scene,surface,encode

ARMS = ("shuffled","grouped","true","mismatch")


def views(split,seed,index):
    p,m,a,bg = scene(split,seed,index)
    family = p["typical" if split=="train" else "random"]
    linear = bg*(1-a)+a*surface(family,p["tile_seed"])
    images = np.stack([encode(linear*(2.**ev)) for ev in C["lighting"]],1)
    return images,p


def schedules(ids,seed):
    """Image index is scene index * 4 + exposure index. Each batch has
    four images per class and eight per exposure in both schedules."""
    rng = np.random.default_rng([seed,219])
    n = len(ids)//8
    assert n%2==0
    groups = []
    for c in range(8):
        pool = np.flatnonzero(ids//200==c)
        assert len(pool)==n
        # Arrange distinct physical identities in adjacent pairs.
        for _ in range(1000):
            pairs = rng.permutation(pool).reshape(-1,2)
            clash = ids[pairs[:,0]]==ids[pairs[:,1]]
            if not clash.any():
                break
        else:
            raise ValueError("Unable to find distinct same-class partners")
        groups.append(pairs)
    # Shuffle the second transition of each scene independently in time.
    # Four classes take one transition and four the complementary transition.
    pairs = np.stack(groups,axis=1)
    first = []
    second = []
    for row in pairs:
        order = rng.permutation(4)
        side = rng.permutation(np.repeat([0,1],4))
        for lighting,dest in ((side,first),(1-side,second)):
            ev = order.reshape(2,2)[lighting]
            dest.append((row[:,:,None]*4+ev[:,None,:]).reshape(32))
    grouped = rng.permutation(np.array(first+second))
    # Break scene links within each class/exposure stratum, keeping even the
    # slot-by-slot sequence of labels and lighting identical in all arms.
    free = grouped.copy()
    strata = (ids[grouped//4]//200)*4+grouped%4
    for j in range(32):
        slots = strata==j
        free[slots] = rng.permutation(grouped[slots])
    return free,grouped


def audit(ids,free,grouped):
    assert np.isin(ids,IDS["train"]).all()
    assert len(ids)*4==C["batch"]*C["steps"]
    for order in (free,grouped):
        assert np.array_equal(np.sort(order.ravel()),np.arange(4*len(ids)))
        assert np.all(np.sort(ids[order//4]//200,axis=1)==np.repeat(np.arange(8),4))
        assert np.all(np.sort(order%4,axis=1)==np.repeat(np.arange(4),8))
    assert np.array_equal(free%4,grouped%4)
    assert np.array_equal(ids[free//4]//200,ids[grouped//4]//200)
    blocks = grouped.reshape(-1,4)
    assert np.all(blocks[:,0]//4==blocks[:,1]//4)
    assert np.all(blocks[:,2]//4==blocks[:,3]//4)
    assert np.all(blocks[:,0]%4!=blocks[:,1]%4)
    assert np.all(blocks[:,:2]%4==blocks[:,2:]%4)
    assert np.all(ids[blocks[:,0]//4]!=ids[blocks[:,2]//4])
    assert np.all(ids[blocks[:,0]//4]//200==ids[blocks[:,2]//4]//200)
    return dict(images=free.size,scenes=len(ids),identities=len(np.unique(ids)),
                shuffled_repeat_scenes=int(sum(32-len(np.unique(b//4)) for b in free)),
                transitions=np.bincount(np.abs(blocks[:,0]%4-blocks[:,1]%4),minlength=4).tolist())


def bank(seed):
    images,ids,families = [],[],[]
    for i in range(C["steps"]//4):
        x,p = views("train",seed,i)
        images.append(x)
        ids.append(p["ids"])
        families.append(p["typical"])
    ids = np.concatenate(ids)
    data = np.concatenate(images).reshape(-1,32,32,3)
    chunks = [schedules(ids[start:start+4000],seed+start)
              for start in range(0,len(ids),4000)]
    free,grouped = (np.concatenate([part[j]+16000*k for k,part in enumerate(chunks)])
                    for j in range(2))
    if C["version"]==11:
        with np.load(ROOT.parent/"v10"/f"order-{seed}.npz") as ref:
            assert np.array_equal(ids[:4000],ref["ids"])
            assert np.array_equal(np.concatenate(families)[:4000],ref["families"])
            assert np.array_equal(free[:500],ref["shuffled"])
            assert np.array_equal(grouped[:500],ref["grouped"])
    stats = audit(ids,free,grouped)
    assert data.any((1,2,3)).all()
    np.savez_compressed(ROOT/f"order-{seed}.npz",ids=ids,families=np.concatenate(families),
                       shuffled=free,grouped=grouped)
    return data,ids,free,grouped,stats
