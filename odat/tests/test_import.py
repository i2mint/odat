"""Smoke test: the package imports."""


def test_package_imports():
    import odat

    assert odat.__name__ == "odat"
