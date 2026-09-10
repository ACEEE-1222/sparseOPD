from sparse_opd.evaluation.scoring import summarize


def test_mean_and_pass_use_different_denominators():
    rows = [{"id": str(i), "correct": i == 0 and j == 0, "hit_cap": j == 7}
            for i in range(2) for j in range(8)]
    assert summarize(rows) == {"problems": 2, "samples_per_problem": 8,
                               "mean@8": 6.25, "pass@8": 50.0, "hit_cap": 12.5}
