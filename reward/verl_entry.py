from reward.score import Trajectory, compute


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs) -> dict:
    extra_info = extra_info or {}
    traj = Trajectory.build(ground_truth["answers"], ground_truth["gold_titles"], extra_info["grasp_trace"])
    result = compute(traj)
    result["excluded"] = float(bool(extra_info.get("grasp_excluded", 0)))
    return result
