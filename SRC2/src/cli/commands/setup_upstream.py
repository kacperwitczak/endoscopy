import json
import subprocess

from src.utils.config import PROJECT_ROOT

ROOT = PROJECT_ROOT


def main():
    import argparse

    argparse.ArgumentParser(
        description="Prepare the pinned CUT/FastCUT and CycleGAN repositories"
    ).parse_args()
    lock = json.loads((ROOT / "third_party.lock.json").read_text(encoding="utf-8"))
    for name, spec in lock.items():
        target = ROOT / "third_party" / name
        if not target.exists():
            subprocess.run(["git", "clone", spec["url"], str(target)], check=True)
        subprocess.run(
            ["git", "-C", str(target), "fetch", "origin", spec["commit"]], check=True
        )
        actual = subprocess.check_output(
            ["git", "-C", str(target), "rev-parse", "HEAD"], text=True
        ).strip()
        if actual != spec["commit"]:
            if subprocess.check_output(
                ["git", "-C", str(target), "status", "--porcelain"], text=True
            ).strip():
                raise RuntimeError(
                    f"Refusing to overwrite changed upstream checkout: {target}"
                )
            subprocess.run(
                ["git", "-C", str(target), "checkout", "--detach", spec["commit"]],
                check=True,
            )
        print(name, spec["commit"])


if __name__ == "__main__":
    main()
