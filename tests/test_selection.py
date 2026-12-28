"""The model for Agent Nexus is chosen by validation score: best setting, then best seed."""

from rft.report import selection


def run(name, ndcg):
    return {"name": name, "means": {"hybrid_rerank": {"ndcg@10": ndcg}}}


def test_best_mean_wins_then_best_seed():
    lines = selection({
        "baseline": [run("baseline", 0.70)],
        "steady": [run("steady-s13", 0.79), run("steady-s42", 0.81)],
        "lucky": [run("lucky-s13", 0.60), run("lucky-s42", 0.90)],  # best single run, worse mean
    })
    assert any("steady **(chosen)**" in line for line in lines)
    assert "`steady-s42`" in lines[-1]
