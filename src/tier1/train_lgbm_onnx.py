from pathlib import Path

import numpy as np
import onnxruntime as ort
from lightgbm import LGBMClassifier
from onnx import TensorProto, helper


def export_lgbm_to_onnx(model: LGBMClassifier, num_features: int, onnx_path: Path) -> Path:
    dump = model.booster_.dump_model()

    tree_ids = []
    node_ids = []
    feature_ids = []
    thresholds = []
    modes = []
    true_ids = []
    false_ids = []

    leaf_tree_ids = []
    leaf_node_ids = []
    leaf_target_ids = []
    leaf_weights = []

    def visit_node(tree_idx: int, node: dict, counter: list[int]) -> int:
        nid = counter[0]
        counter[0] += 1
        pos = len(tree_ids)

        tree_ids.append(tree_idx)
        node_ids.append(nid)
        feature_ids.append(0)
        thresholds.append(0.0)
        modes.append("LEAF")
        true_ids.append(0)
        false_ids.append(0)

        if "split_index" in node:
            left_id = visit_node(tree_idx, node["left_child"], counter)
            right_id = visit_node(tree_idx, node["right_child"], counter)
            feature_ids[pos] = int(node["split_feature"])
            thresholds[pos] = np.float32(node["threshold"]).item()
            modes[pos] = "BRANCH_LEQ"
            true_ids[pos] = left_id
            false_ids[pos] = right_id
        else:
            leaf_tree_ids.append(tree_idx)
            leaf_node_ids.append(nid)
            leaf_target_ids.append(0)
            leaf_weights.append(float(node["leaf_value"]))
        return nid

    for t_idx, tree_info in enumerate(dump["tree_info"]):
        visit_node(t_idx, tree_info["tree_structure"], [0])

    ensemble_node = helper.make_node(
        "TreeEnsembleRegressor",
        inputs=["X"],
        outputs=["raw_logit"],
        domain="ai.onnx.ml",
        n_targets=1,
        nodes_treeids=tree_ids,
        nodes_nodeids=node_ids,
        nodes_featureids=feature_ids,
        nodes_values=thresholds,
        nodes_modes=modes,
        nodes_truenodeids=true_ids,
        nodes_falsenodeids=false_ids,
        target_treeids=leaf_tree_ids,
        target_nodeids=leaf_node_ids,
        target_ids=leaf_target_ids,
        target_weights=leaf_weights,
    )
    sigmoid_node = helper.make_node("Sigmoid", inputs=["raw_logit"], outputs=["prob"])

    graph = helper.make_graph(
        [ensemble_node, sigmoid_node],
        "tier1_lgbm_scorer",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [None, num_features])],
        [helper.make_tensor_value_info("prob", TensorProto.FLOAT, [None, 1])],
    )
    onnx_model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 15), helper.make_opsetid("ai.onnx.ml", 3)],
    )
    onnx_model.ir_version = 8

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    onnx_path.write_bytes(onnx_model.SerializeToString())
    return onnx_path


def load_onnx_session(onnx_path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])


def score_onnx(session: ort.InferenceSession, matrix: np.ndarray) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float32)
    outputs = session.run(["prob"], {"X": arr})[0]
    return outputs.reshape(-1)


def train_and_export_tier1(x_train: np.ndarray, y_train: np.ndarray, onnx_path: Path) -> tuple[LGBMClassifier, ort.InferenceSession]:
    model = LGBMClassifier(
        n_estimators=90,
        num_leaves=15,
        learning_rate=0.05,
        random_state=42,
        verbosity=-1,
        n_jobs=2,
    )
    model.fit(x_train, y_train)
    export_lgbm_to_onnx(model, x_train.shape[1], onnx_path)
    session = load_onnx_session(onnx_path)

    sample = np.asarray(x_train[:64], dtype=np.float32)
    onnx_preds = score_onnx(session, sample)
    lgbm_preds = model.predict_proba(sample)[:, 1]
    if float(np.max(np.abs(onnx_preds - lgbm_preds))) > 1e-4:
        raise ValueError("ONNX exported probabilities diverged from LightGBM")

    return model, session
