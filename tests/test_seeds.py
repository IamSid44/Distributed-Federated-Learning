from dfl.common.seeds import derive_seed


def test_derive_seed_is_stable_and_key_sensitive():
    a = derive_seed(42, "batches", "c001", 7)
    assert a == derive_seed(42, "batches", "c001", 7)
    assert a != derive_seed(42, "batches", "c001", 8)
    assert a != derive_seed(42, "batches", "c002", 7)
    assert a != derive_seed(43, "batches", "c001", 7)
    assert 0 <= a < 2**63
