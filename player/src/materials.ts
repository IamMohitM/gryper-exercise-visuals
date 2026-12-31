import * as T from 'three'
import {NEUTRAL_BRAND, type BrandSpec, type Studio} from './config'

export type MaterialUniforms = {
  uOn: {value: number}
  uFinish: {value: number}
  uHide: {value: number}
  uBias: {value: number}
  uPush: {value: number}
  uPri: {value: T.Color}
  uSup: {value: T.Color}
}

export type MuscleColorOptions = {
  enabled?: boolean
  primary?: T.ColorRepresentation
  supporting?: T.ColorRepresentation
}

// One uniform block per player or model updates shading without recompiling shaders.
// uOn fades the muscle highlight; uFinish blends in stylized shading for Minimal and Transparent.
export function createMaterialUniforms(): MaterialUniforms {
  return {
    uOn: {value: 1},
    uFinish: {value: 0},
    uHide: {value: 1},
    uBias: {value: .002},
    uPush: {value: .003},
    uPri: {value: new T.Color('#db5549')},
    uSup: {value: new T.Color('#17877d')},
  }
}

// Stylized detail used when uFinish is active. Bind-space positions follow skinning.
const styled: Record<string, string> = {
  'body.surface': `
    float shade = dot(normal,normalize(vec3(-.50,.67,.65)));
    float band = smoothstep(.04,.19,shade);
    outgoingLight *= mix(vec3(.84,.73,.78),vec3(1.12,1.08,1.02),band);
    outgoingLight += vec3(.085,.042,.024)*smoothstep(.8,.94,shade);
    outgoingLight += edgeLight * .46;`,
  'attachment.hair': `
    float sheen = smoothstep(.50,.72,normal.y) * (1.0-smoothstep(.76,.93,normal.y));
    outgoingLight += vec3(.052,.032,.022)*sheen + edgeLight * .28;`,
  'equipment.rubber': `
    float radius = length(restPoint.yz);
    float aa = max(.001,fwidth(radius));
    float line = 1.0-smoothstep(.002,.002+aa,abs(radius-.161));
    float hub = 1.0-smoothstep(.003,.003+aa,abs(radius-.064));
    outgoingLight *= 1.0+.35*smoothstep(.072,.078,radius);
    outgoingLight += vec3(.49,.32,.145)*(line+hub)*abs(normalize(restNormal).x);
    outgoingLight += edgeLight*.27;`,
  'equipment.chrome': `
    float strip = smoothstep(.4,.56,normal.y)-smoothstep(.71,.81,normal.y);
    outgoingLight = outgoingLight*(.52+.42*smoothstep(-.7,.1,normal.y))
        + vec3(.94,.97,1.)*strip + edgeLight*.35;`,
  'clothing': `
    float seam = dot(restPoint,vec3(125.,-110.,60.));
    float stitch = (1.0-smoothstep(.18,.55,fwidth(seam))) * sin(seam*6.283);
    outgoingLight *= 1.16 + stitch*.10;
    outgoingLight += edgeLight*.25 + vec3(.015,.019,.026)*pow(1.-facing,2.);`,
}

const kindOf = (name: string) => Object.keys(styled).find(k => name.startsWith(k))

function compile(mat: T.MeshStandardMaterial, tinted: boolean, uniforms: MaterialUniforms) {
  const name = mat.name, kind = kindOf(name)
  const body = name.startsWith('body'), cloth = name.startsWith('clothing')
  mat.customProgramCacheKey = () => `ev-${kind}-${tinted}`
  mat.onBeforeCompile = shader => {
    Object.assign(shader.uniforms, uniforms)
    const varyings = 'varying vec3 restPoint; varying vec3 restNormal;\n'
    shader.vertexShader = varyings + 'uniform float uBias; uniform float uPush;\n' + shader.vertexShader
      .replace('#include <begin_vertex>', '#include <begin_vertex>\nrestPoint=position; restNormal=normal;' +
        // Tight garments sit 3 mm off the skin and 2 mm toward the camera in view space.
        (cloth ? '\ntransformed += objectNormal * uPush;' : ''))
    if (cloth) {
      shader.vertexShader = shader.vertexShader.replace('#include <project_vertex>', `#include <project_vertex>
      mvPosition.xyz *= 1.0 - uBias / max(length(mvPosition.xyz), 0.01);
      gl_Position = projectionMatrix * mvPosition;`)
    }
    let fragment = varyings +
      'uniform float uOn; uniform float uHide; uniform float uFinish; uniform vec3 uPri; uniform vec3 uSup;\n' +
      shader.fragmentShader
    if (tinted) {
      fragment = fragment.replace('#include <color_fragment>', `
      #if defined( USE_COLOR ) || defined( USE_COLOR_ALPHA )
        ${body ? 'if (vColor.b > 0.5 && uHide > 0.5) discard;  // skin covered by a garment' : ''}
        float lum = dot(diffuseColor.rgb, vec3(0.299, 0.587, 0.114));
        float sup = smoothstep(0.08, 0.75, vColor.g), pri = smoothstep(0.08, 0.75, vColor.r);
        diffuseColor.rgb = mix(diffuseColor.rgb, uSup * (0.55 + 0.9 * lum), sup * 0.78 * uOn);
        diffuseColor.rgb = mix(diffuseColor.rgb, uPri * (0.55 + 0.9 * lum), pri * 0.82 * uOn);
        ${cloth ? 'if (!gl_FrontFacing) diffuseColor.rgb = diffuse * 0.55;  // garment lining' : ''}
      #endif`)
    }
    if (kind) {
      fragment = fragment.replace('#include <opaque_fragment>', `{
      vec3 plainLight = outgoingLight;
      float facing = clamp(normal.z,0.,1.);
      vec3 edgeLight = mix(vec3(.36,.57,.95),vec3(1.,.69,.38),smoothstep(-.3,.3,normal.x))
        * (1.-smoothstep(.08,.48,facing))*smoothstep(-.6,.4,normal.y);
      ${styled[kind]}
      outgoingLight = mix(plainLight, outgoingLight, uFinish);
    }
    #include <opaque_fragment>`)
    }
    shader.fragmentShader = fragment
  }
}

export function prepareMesh(mesh: T.Mesh, uniforms: MaterialUniforms) {
  const mat = mesh.material as T.MeshStandardMaterial
  mesh.castShadow = true
  mesh.receiveShadow = false
  mesh.frustumCulled = false
  Object.assign(mat.userData, {base: mat.color.clone(), metalness: mat.metalness, roughness: mat.roughness})
  const tinted = !!mesh.geometry.getAttribute('color')
  mat.vertexColors = tinted
  if (mat.name.startsWith('clothing')) {
    // Double-sided so the lining shows instead of a hole where hidden skin is discarded.
    mat.side = T.DoubleSide
    mat.polygonOffset = true
    mat.polygonOffsetFactor = -1
    mat.polygonOffsetUnits = -2
  }
  compile(mat, tinted, uniforms)
  return mat
}

export function setMuscleColors(
  target: MaterialUniforms | {uniforms: MaterialUniforms},
  options: MuscleColorOptions,
) {
  const uniforms = 'uniforms' in target ? target.uniforms : target
  if (options.enabled !== undefined) uniforms.uOn.value = options.enabled ? 1 : 0
  if (options.primary !== undefined) uniforms.uPri.value.set(options.primary)
  if (options.supporting !== undefined) uniforms.uSup.value.set(options.supporting)
}

// Applies room shading for Dark gym and Light studio, or stylized shading for Minimal and Transparent.
// Only uniform and material values change, so switching never triggers a shader recompile.
export function applyLook(
  materials: T.MeshStandardMaterial[],
  uniforms: MaterialUniforms,
  studio: Studio,
  brand: BrandSpec = NEUTRAL_BRAND,
) {
  const room = studio.kind === 'gym' || studio.kind === 'studio'
  const {shorts, top, plates} = brand.garments
  uniforms.uFinish.value = room ? 0 : 1
  for (const mat of materials) {
    const name = mat.name
    mat.color.copy(mat.userData.base)
    if (name.startsWith('equipment.brand')) mat.visible = Boolean(brand.show.equipment)
    mat.metalness = room ? 0 : .02
    mat.roughness = room ? (name.startsWith('body') ? .55 : .8) : .68
    if (name.startsWith('body.surface')) mat.color.set(room ? '#d79f7c' : '#dfa583')
    if (name.startsWith('attachment.hair')) mat.color.set(room ? '#231a17' : '#352623')
    if (name.startsWith('equipment.chrome')) {
      mat.color.set(room ? '#cfd3da' : '#cdd2da')
      mat.metalness = room ? .8 : .43
      mat.roughness = room ? .25 : .27
    } else if (name.startsWith('equipment') && room) {
      mat.metalness = mat.userData.metalness
      mat.roughness = mat.userData.roughness
    }
    if (name.startsWith('clothing.shorts') && shorts) mat.color.set(shorts)
    if (name.startsWith('clothing.sports_bra') && top) mat.color.set(top)
    if (name.startsWith('equipment.rubber') && plates) mat.color.set(plates)
  }
}
