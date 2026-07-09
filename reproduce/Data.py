def relative(*pairs):
    assert(len(pairs) >= 1)

    hashes = pairs[0][0].keys()
    for A, B in pairs:
        assert(A.keys() == hashes)
        assert(B.keys() == hashes)

    data = ([pair[0][hash] / pair[1][hash] for hash in hashes] for pair in pairs )

    return *data, hashes

def absolute(A, B):
    assert(A.keys() == B.keys())
    hashes = list(set.intersection(set(A.keys()), set(B.keys())))

    data_x = [A[hash] for hash in hashes]
    data_y = [B[hash] for hash in hashes]
    return data_x, data_y, hashes
