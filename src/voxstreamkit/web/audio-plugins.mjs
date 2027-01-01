// Replace either import with a local adapter. No changes to the ASR protocol,
// playback scheduler or translation UI are needed. See API.md.
import {browserPickup, browserEcho} from "./capture.mjs";

export const plugins = {pickup:browserPickup, echo:browserEcho};
