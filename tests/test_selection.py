from sparse_opd.training.selection import selected_positions


def test_all_response_positions_are_supervised():
    assert selected_positions({"response_ids": [1, 2, 3]}) == [0, 1, 2]


def test_on_policy_repetition_suffix_is_masked():
    row = {"response_ids": list(range(300)) + [400, 401] * 256}
    assert selected_positions(row) == list(range(300))
    assert selected_positions(row, mask_repetition=False) == list(range(812))


def test_lowp_selects_per_trajectory_and_restores_order():
    row = {"response_ids": [1, 2, 3, 4, 5, 6], "old_model_logprobs": [-1, -3, -3, -2, -5, -1]}
    assert selected_positions(row, 0.4) == [1, 2, 4]


def test_lowp_excludes_periodic_suffix():
    row = {"response_ids": list(range(300)) + [400, 401] * 256,
           "old_model_logprobs": [-1.0] * 300 + [-20.0] * 512}
    selected = selected_positions(row, 0.4)
    assert len(selected) == 120
    assert selected == list(range(120))
