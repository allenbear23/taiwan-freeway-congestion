import React from "react";
import { Audio, staticFile } from "remotion";
import { TransitionSeries, linearTiming } from "@remotion/transitions";
import { fade } from "@remotion/transitions/fade";
import { slide } from "@remotion/transitions/slide";
import { SCENES } from "./data/projectData";
import { LGB_SCENES } from "./data/lgbData";
import { SceneShell } from "./components/Layout";
import { Scene01Overview, Scene02SingleTask, Scene03LogRatio, Scene04Weights } from "./scenes/ScenesPart1";
import { Scene06CNYChart, Scene07LocalTrips, Scene08Summary } from "./scenes/ScenesPart2";
import { LgbScene01SplitGain, LgbScene02LeafWise, LgbScene03Boosting } from "./scenes/LgbDeepDive";

export const TRANSITION_FRAMES = 15;

// Full 10-scene sequence: Scenes 1-4 + 3-scene LightGBM Deep-Dive + Scenes 6-8
export const MERGED_SCENES = [
  { meta: SCENES[0], badgeTitle: "資料來源", Comp: Scene01Overview },
  { meta: SCENES[1], badgeTitle: "單一任務", Comp: Scene02SingleTask },
  { meta: SCENES[2], badgeTitle: "對數壅塞倍率", Comp: Scene03LogRatio },
  { meta: SCENES[3], badgeTitle: "純因果特徵", Comp: Scene04Weights },
  { meta: LGB_SCENES[0], badgeTitle: "LightGBM 切點與 Gain", Comp: LgbScene01SplitGain },
  { meta: LGB_SCENES[1], badgeTitle: "LightGBM 條件分流", Comp: LgbScene02LeafWise },
  { meta: LGB_SCENES[2], badgeTitle: "LightGBM 殘差接力", Comp: LgbScene03Boosting },
  { meta: SCENES[5], badgeTitle: "P90 風險帶與即時修正", Comp: Scene06CNYChart },
  { meta: SCENES[6], badgeTitle: "超額延滯對帳", Comp: Scene07LocalTrips },
  { meta: SCENES[7], badgeTitle: "防洩漏時間牆", Comp: Scene08Summary },
] as const;

export const MERGED_TOTAL_FRAMES =
  MERGED_SCENES.reduce((acc, s) => acc + s.meta.durationInFrames, 0) -
  (MERGED_SCENES.length - 1) * TRANSITION_FRAMES;

export const HighwayExplainerVideo: React.FC = () => {
  const total = MERGED_SCENES.length;
  return (
    <TransitionSeries>
      {MERGED_SCENES.map((item, idx) => {
        const { meta, badgeTitle, Comp } = item;
        const badge = `${String(idx + 1).padStart(2, "0")} / ${total}  ${badgeTitle}`;
        return (
          <React.Fragment key={meta.id}>
            <TransitionSeries.Sequence durationInFrames={meta.durationInFrames}>
              <Audio src={staticFile(meta.audio)} />
              <SceneShell
                badge={badge}
                title={meta.title}
                subtitle=""
                cues={meta.cues}
                sceneIndex={idx}
                totalScenes={total}
              >
                <Comp />
              </SceneShell>
            </TransitionSeries.Sequence>
            {idx < total - 1 && (
              <TransitionSeries.Transition
                presentation={idx % 2 === 0 ? fade() : slide({ direction: "from-right" })}
                timing={linearTiming({ durationInFrames: TRANSITION_FRAMES })}
              />
            )}
          </React.Fragment>
        );
      })}
    </TransitionSeries>
  );
};
