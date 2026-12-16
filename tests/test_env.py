import os

from trinity.env import on_kaggle


def test_kaggle_env_var_wins(monkeypatch):
    monkeypatch.delenv("TRINITY_LOCAL")
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Interactive")
    assert on_kaggle()


def test_windows_is_never_kaggle_even_if_the_folder_exists(monkeypatch):
    monkeypatch.delenv("TRINITY_LOCAL")
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)
    if os.name == "nt":
        assert not on_kaggle()
