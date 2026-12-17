from pathlib import Path

import mujoco


MODEL_PATH = Path(__file__).resolve().parent / "models" / "demo.xml"


def main() -> None:
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    initial_height = float(data.body("ball").xpos[2])

    for _ in range(500):
        mujoco.mj_step(model, data)

    final_height = float(data.body("ball").xpos[2])
    if not (initial_height > 0.5 and 0.08 <= final_height <= 0.12):
        raise RuntimeError(f"Unexpected ball height after simulation: {final_height:.3f} m")

    print(
        f"MuJoCo {mujoco.__version__}: OK "
        f"({data.time:.2f} s simulated, ball {initial_height:.3f} -> {final_height:.3f} m)"
    )


if __name__ == "__main__":
    main()
