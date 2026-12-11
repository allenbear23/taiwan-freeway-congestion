import React from "react";
import { Composition } from "remotion";
import { FPS } from "./data/projectData";
import { LGB_FPS, LGB_SCENES } from "./data/lgbData";
import { HighwayExplainerVideo, MERGED_TOTAL_FRAMES } from "./Video";
import { LgbDeepDiveVideo, LGB_TRANSITION } from "./scenes/LgbDeepDive";

const LGB_DURATION =
  LGB_SCENES.reduce((acc, s) => acc + s.durationInFrames, 0) -
  (LGB_SCENES.length - 1) * LGB_TRANSITION;

export const RemotionRoot: React.FC = () => {
  return (
    <>
      <Composition
        id="HighwayExplainer"
        component={HighwayExplainerVideo}
        durationInFrames={MERGED_TOTAL_FRAMES}
        fps={FPS}
        width={1920}
        height={1080}
      />
      <Composition
        id="LgbDeepDive"
        component={LgbDeepDiveVideo}
        durationInFrames={LGB_DURATION}
        fps={LGB_FPS}
        width={1920}
        height={1080}
      />
    </>
  );
};
