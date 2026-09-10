from sparse_opd.training.selection import selected_positions


def test_all_response_positions_are_supervised():
    assert selected_positions({"response_ids": [1, 2, 3]}) == [0, 1, 2]


def test_on_policy_repetition_suffix_is_masked():
    row = {"response_ids": list(range(300)) + [400, 401] * 256}
    assert selected_positions(row) == list(range(300))
    assert selected_positions(row, mask_repetition=False) == list(range(812))
