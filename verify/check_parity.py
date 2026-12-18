"""Machine-checked parity and lint verification between paper/main.tex and
verify/constants_certified.json (also run in CI).
"""

import json
import os
import re

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEX_PATH = os.path.join(REPO_ROOT, "paper", "main.tex")
CERT_PATH = os.path.join(REPO_ROOT, "verify", "constants_certified.json")


def main():
    with open(TEX_PATH, "r", encoding="utf-8") as f:
        tex = f.read()
    with open(CERT_PATH, "r", encoding="utf-8") as f:
        cert = json.load(f)

    # 1. Branding and dash hygiene
    assert "--" not in tex, "Found '--' in paper/main.tex"
    assert "\u2013" not in tex and "\u2014" not in tex, "Found unicode dash in paper/main.tex"
    assert "Llu\u00eds" not in tex and "\\'i" not in tex and "\\'\\i" not in tex, "Found accented Lluis in paper/main.tex"
    assert "Lluis Eriksson" in tex, "Canonical author name missing in paper/main.tex"

    # 2. Every decimal constant with >= 6 decimal places in paper/main.tex must match constants_certified.json
    cert_str = json.dumps(cert)
    nums = sorted(set(re.findall(r"\d+\.\d{6,}", tex)))
    missing = [n for n in nums if n not in cert_str]
    assert not missing, f"Uncertified constants in paper/main.tex: {missing}"
    print(f"PARITY_OK: {len(nums)} high-precision constants matched digit-for-digit against constants_certified.json")


if __name__ == "__main__":
    main()
