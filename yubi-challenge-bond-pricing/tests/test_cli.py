import json, os, subprocess, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ENV = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"))


def run(*a):
    return subprocess.run([sys.executable, "-m", "yubi_bonds", *a], capture_output=True, text=True, env=ENV, cwd=ROOT)


def test_cli_price_matches_excel_vector():
    r = run("price", "--issue", "2007-01-15", "--maturity", "2017-11-15", "--settlement", "2008-02-15",
            "--coupon", "0.0575", "--yield", "0.065")
    assert r.returncode == 0, r.stderr
    assert abs(json.loads(r.stdout)["clean"] - 94.63436162) < 1e-7


def test_demo_is_reproducible(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    assert run("demo", "--out", str(a)).returncode == 0
    assert run("demo", "--out", str(b)).returncode == 0
    sa, sb = (json.load(open(p / "summary.json")) for p in (a, b))
    assert sa["results_sha256"] == sb["results_sha256"]
    assert (a / "results.csv").read_bytes() == (b / "results.csv").read_bytes()
