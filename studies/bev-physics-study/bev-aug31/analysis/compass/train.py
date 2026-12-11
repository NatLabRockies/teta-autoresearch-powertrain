"""Train every model in `models.ALL` on the training journeys, into models/.

pixi run python train.py            # all of them
pixi run python train.py pbe        # just some: rf, dg, pb, pbs, pbw, pbe, pbr, pbl
"""

from __future__ import annotations

import sys
import time

import common as C
import models as M


def main() -> None:
    wanted = set(sys.argv[1:]) or {m.key for m in M.ALL}
    df = C.load_data()
    train = df[~df["is_test"]].reset_index(drop=True)
    print(
        f"links {len(df):,}  journeys {df['journey_id'].nunique():,}  "
        f"training links {len(train):,}",
        flush=True,
    )
    C.MODELS_DIR.mkdir(exist_ok=True)
    for cls in M.ALL:
        if cls.key not in wanted:
            continue
        t0 = time.time()
        print(f"{cls.key}: training", flush=True)
        cls().fit(train).save()
        print(f"{cls.key}: done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
