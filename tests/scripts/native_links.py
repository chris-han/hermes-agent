"""Exercise directory redirects without Windows symbolic-link privileges."""
import os


def directory_link(path, target):
    if os.name == "nt":
        import _winapi

        _winapi.CreateJunction(str(target), str(path))
    else:
        path.symlink_to(target, target_is_directory=True)
