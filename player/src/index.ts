export {
  fps,
  joinUrl,
  NEUTRAL_BRAND,
  profiles,
  resolveExerciseId,
  resolveStudio,
  studios,
  views,
  type AthleteEntry,
  type BrandColors,
  type BrandShape,
  type BrandSpec,
  type CameraFraming,
  type ExerciseEntry,
  type LibraryIndex,
  type Profile,
  type Step,
  type Studio,
  type StudioId,
  type StudioKind,
  type View,
} from './config'

export {
  applyLook,
  createMaterialUniforms,
  prepareMesh,
  setMuscleColors,
  type MaterialUniforms,
  type MuscleColorOptions,
} from './materials'

export {
  loadModel,
  seekModel,
  type LoadModelOptions,
  type Model,
} from './motion'

export {createStage, type Stage} from './stage'
export {buildEnvironment, disposeStudioLight, type EnvName} from './gym/env'
export {brandEnvironment, ensureBrandFont, loadBrandFont, logoTexture} from './gym/brand'
export {fetchBrand, fetchLibraryIndex, normalizeBrand} from './library'
export {ExercisePlayerElement, registerExercisePlayer} from './element'
