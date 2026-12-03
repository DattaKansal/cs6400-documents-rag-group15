from src.selection.aspect import assemble_selection

IDS = ["c1", "c2", "c3", "c4", "c5", "c6", "c7"]


def test_selected_chunks_follow_reranker_order():
    assert assemble_selection([6, 2, 4], IDS, 3) == ["c2", "c4", "c6"]


def test_short_selection_is_filled_from_the_reranker():
    assert assemble_selection([5], IDS, 3) == ["c5", "c1", "c2"]


def test_empty_selection_falls_back_to_reranker_top_k():
    assert assemble_selection([], IDS, 5) == IDS[:5]


def test_depth_equal_to_k_returns_the_reranker_set():
    # Why tuning skips depth 5: any selection from the top 5 fills back to the same set.
    for selected in ([1], [3, 5], [2, 4, 1, 5, 3]):
        assert set(assemble_selection(selected, IDS[:5], 5)) == set(IDS[:5])
