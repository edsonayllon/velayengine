# What the engine supports

A checklist of rendering, animation, audio and world-building techniques, and where Velay stands on
each. "New" came with the film, sky, light, surface, motion, water and weather work of December 2026.

| | Means | Items |
|---|---|---|
| Yes | It was here already | 101 |
| **New** | Just added | 220 |
| Partly | Some of it works; the note says what doesn't | 10 |
| By hand | A way of working, not a feature; the note names what helps | 12 |
| Not yet | Not built | 5 |
| Not from the cloud | Needs a vendor's SDK and hardware to build and check | 3 |

Everything new is off until it is set: a game that names none of it draws the same picture as before. (But for
model files with colours at their vertices, which show them now, as the format says they should.)

## Lighting

| Technique | Support | How |
|---|---|---|
| Global Illumination (GI) | **New** | `Environment.live_light` as the game runs, `LightProbes` baked; close up `near_light` |
| Real-time GI | **New** | `Environment.live_light {reach, spacing}`: sun, lamps, sky and glowing surfaces, whatever moves |
| Baked GI | Yes | `LightProbes`, then `light.bake` |
| Lightmaps | **New** | `LightMap` on a still shape or model, then `light.bake`, which lays the mesh out flat by itself; bounce and sky light, while the sun and lamps stay live |
| Light Probes | Yes | `LightProbes` |
| Irradiance Volumes | Yes | `LightProbes {size, spacing}` is one |
| DDGI (Dynamic Diffuse Global Illumination) | **New** | `live_light` keeps such a grid of probes about the camera, a quarter of their rays traced each frame, through blocks and not with ray tracing hardware |
| Radiance Cache | Partly | `ray_tracing.bounce` reads what the last frame gathered where the picture saw the place, and `live_light`'s probes elsewhere; no cache of its own over the world |
| Surfel GI | Not yet | `ray_tracing.bounce` does its job from the picture's own points |
| Voxel GI (VXGI) | **New** | `live_light` draws the scene into blocks and lights them; rays walk them one by one, no cones |
| Screen-Space GI (SSGI) | **New** | `Environment.near_light {bounce}`: one bounce, from what the picture shows |
| Lumen-style Hybrid GI | **New** | `ray_tracing {bounce, reflections}` with `live_light` for what the rays meet and `screen_reflections`; on a GPU without ray queries the last two and `near_light` |
| Multi-Bounce Indirect Light | Yes | `light.bake`; `live_light` adds a bounce each time round |
| Color Bleeding | Yes | `light.bake` |
| Sky Light | Yes | The sky lights everything on its own |
| Skylight Occlusion | Yes | From the probes, and close up from ambient occlusion |
| Bent Normals | **New** | In `near_light`: what light is left comes from the open side |
| Spherical Harmonics (SH) Lighting | **New** | The light of a physical or photographed sky |
| Image-Based Lighting (IBL) | Yes | Reflections of the sky or of the room (`ReflectionProbe`), blurred by roughness |
| HDRI Environment Lighting | **New** | `Environment.hdri` (.hdr files) |
| Physical Sun & Sky | **New** | `Environment.atmosphere` |
| Directional Light | Yes | `Light {kind: directional}` |
| Point / Spot / Rect / Area Lights | **New** | Rectangles are new: `Light {kind: rect, size}` |
| LTC Area Lights | **New** | How `rect` lights are shaded, with soft shadows |
| IES Light Profiles | **New** | `Light.profile` |
| Light Functions / Gobos / Cookies | **New** | `Light.cookie` |
| Emissive Lighting | **New** | Emissive surfaces glow, bloom, and light what is round them: with `ray_tracing.bounce` wherever they stand, with `near_light` on the screen |
| Practical Lights | By hand | A lamp model with a `Light` in it, in lumens and kelvin |
| Motivated Lighting | By hand | Place lights where the scene has a source |
| Three-Point Lighting | By hand | Three `rect` lights, or `FigureLight` on a character |
| Rim Light | Yes | `FigureLight {rim}` |
| Bounce Card / Fill Light | **New** | A large, dim `rect` light |
| Light Portals | **New** | `LightPortal` in a window or a doorway, for `light.bake` |
| Clustered Forward / Deferred Lighting | **New** | Up to 1024 lamps, found by cells of space; the 24 that matter most may cast shadows |
| Tiled Lighting | **New** | The same cells, of the world rather than of the picture |
| Many-Light Sampling | **New** | `ray_tracing.lamps`: each pixel asks after one lamp a frame, the likelier the more light it gives there; `view.trace` asks a few |
| ReSTIR | Partly | `ray_tracing.lamps`: each pixel first tries the lamps its neighbours saw in the last frame, weighed so that the light comes out the same on average. No reservoirs are kept, and light that bounces is not reused this way |
| MegaLights-style Stochastic Lighting | **New** | `ray_tracing.lamps`: shadows of every lamp, soft for a `rect` |
| Light Leaking Prevention | **New** | `ray_tracing.bounce` goes through no wall; probes inside walls are left out, and `live_light` reads none it cannot see (walls far thinner than `spacing` / 8 may still let it by) |
| Physically Based Light Units (Lux, Lumens, Candela) | **New** | `Light.unit` |
| Kelvin Color Temperature | **New** | `Light.kelvin` |
| Time-of-Day Lighting | **New** | `TimeOfDay` |

## Shadows & Occlusion

| Technique | Support | How |
|---|---|---|
| Shadow Maps | Yes |  |
| Cascaded Shadow Maps (CSM) | Yes |  |
| Cascade Blending | Yes |  |
| Virtual Shadow Maps | **New** | `Environment.sharp_shadows`: the sun's shadow in squares as fine as the picture, drawn only where it shows something and again only when something there moves. For a sun that holds still; lamps keep their own maps |
| PCF Soft Shadows | Yes |  |
| PCSS (Percentage-Closer Soft Shadows) | **New** | For the sun with `Light.width_deg`, and for `rect` lights |
| Contact Shadows | **New** | `near_light {contact, contact_length}`, for the sun |
| Screen-Space Shadows | **New** | `near_light {contact, contact_length}`, for the sun |
| Distance Field Shadows | **New** | `ray_tracing {shadows, fields}`: soft sun shadows on a GPU without ray queries (`without_rays`), or everywhere (`always`); figures, cut-outs, what sways and terrain stay in the shadow maps |
| Capsule Shadows | **New** | `Environment.figure_shade {strength, reach}`: of the light from all round, by each bone of a skinned mesh |
| Ray-Traced Shadows | Yes | The sun's, on GPUs with ray queries |
| Cloud Shadows | **New** | `Weather`, or a drifting `cookie` on the sun |
| Shadow Bias / Slope Bias | Yes | Set by the engine |
| Ambient Occlusion (AO) | Yes |  |
| SSAO | Yes |  |
| HBAO+ | **New** | `near_light` does the same by horizons |
| GTAO | **New** | `Environment.near_light {occlusion, radius}`, darkening only the light from all round |
| Ray-Traced AO (RTAO) | Yes |  |
| Distance Field AO | **New** | `ray_tracing {ao, fields}`, by the same distances |
| Baked AO | Yes | The forge bakes it into a model's maps |
| Specular Occlusion | **New** | `surface.micro_shadow`: by the occlusion map, the roughness and the angle; in a `ReflectionProbe` room the open sky no longer shows at all |
| Micro-Shadowing | **New** | `surface.micro_shadow`, by the occlusion map |
| Horizon-Based Occlusion | **New** | `near_light` |

## Reflections

| Technique | Support | How |
|---|---|---|
| Screen-Space Reflections (SSR) | **New** | `Environment.screen_reflections` |
| Hi-Z SSR | **New** | How `scattered_reflections` follows its rays; the plain ones take even steps |
| Reflection Probes | **New** | `ReflectionProbe {size}`, then `reflection.bake` |
| Reflection Captures | **New** | The same: `reflection.bake` looks around from the probe |
| Box-Projected / Parallax-Corrected Cubemaps | **New** | Every `ReflectionProbe`, by its `size` |
| Planar Reflections | Yes | `Reflection` |
| Ray-Traced Reflections | **New** | `ray_tracing.reflections`, and in `view.trace` stills |
| Hybrid Reflections (SSR + RT Fallback) | **New** | `screen_reflections` and `ray_tracing.reflections` together: the screen, then a ray, then the baked room, then the sky |
| Stochastic SSR | **New** | `Environment.scattered_reflections`, with `screen_reflections`; `temporal` takes the last grain out |
| Glossy Reflections | **New** | Of the sky, `rect` lights, baked rooms and what is on the screen |
| Fresnel | Yes |  |
| Specular Highlights | Yes |  |
| Specular Anti-Aliasing | **New** | On any material with a `surface` |

## Ray Tracing & Path Tracing

| Technique | Support | How |
|---|---|---|
| Hardware Ray Tracing | Yes | Shadows and occlusion, where the GPU has it |
| Ray Queries / Inline Ray Tracing | Yes |  |
| BVH (Bounding Volume Hierarchy) | Yes | Built by the driver |
| TLAS / BLAS | Yes |  |
| RT Global Illumination (RTGI) | **New** | `ray_tracing.bounce`, and in `view.trace` stills |
| RT Reflections | **New** | `ray_tracing.reflections`. Figures, glass and cut-outs are met by no ray; the screen shows those it can |
| RT Shadows | Yes |  |
| RT Translucency | Partly | In `view.trace` stills: glass that bends and tints, frosted or clear |
| RT Caustics | Partly | In `view.trace` stills, from things that glow and the sky; the sun and lamps go straight through glass |
| Path Tracing | **New** | `view.trace`: a still worked out path by path, beside the game's own; not for a running game |
| Denoising | Yes | A spatial filter over ray-traced shadow and occlusion |
| SVGF / Temporal Denoiser | **New** | For `bounce` and `lamps`: laid over the last frames, then blurred by how much each pixel strays. Reflections are cleaned over neighbours, and by `temporal` |
| NRD-style Denoising | **New** | The same, with old light held to what the new rays allow; the engine's own, not NVIDIA's library |
| Importance Sampling | Yes | In the sky's blurred reflections |
| Blue Noise Sampling | **New** | The rays of `bounce` and `lamps`; elsewhere interleaved gradient noise, a close stand-in |

## Materials & Surfaces

| Technique | Support | How |
|---|---|---|
| PBR (Physically Based Rendering) | Yes |  |
| Metallic / Roughness Workflow | Yes |  |
| Albedo / Base Color | Yes |  |
| Normal Maps | Yes |  |
| Detail Normal Maps | **New** | A finely tiled `surface.relief` |
| Roughness Maps | Yes |  |
| Height Maps | **New** | `surface.relief` |
| Parallax Occlusion Mapping (POM) | **New** | `surface.relief.depth` |
| Displacement | **New** | `Displace {map, height, detail}`: a height map moves the mesh itself, outline, shadow and all |
| Tessellation | Partly | `Displace {detail, round}` cuts a mesh finer once and rounds it, and it gets simpler with distance; the GPU cuts nothing as it draws |
| Micro-Displacement | Partly | `Displace` with a small `detail`, up to 800 000 triangles a mesh; finer than that is `surface.relief` |
| Triplanar Mapping | **New** | `surface.triplanar` |
| Layered Materials | Yes | Forge material `layers`; `surface` lays more over any model |
| Material Blending | Yes | Forge `layers`, with masks |
| Vertex Color Blending | **New** | The colours of a file's vertices or `MeshGeometry.colors` tint it, or with `surface.corners_place` say where cover, wear and wet go |
| Height-Based Blending | **New** | `surface.cover {hollows}`: what lies on it settles by its height map |
| Clear Coat | **New** | `surface.coat` |
| Anisotropy | **New** | `surface.anisotropy` |
| Sheen | **New** | `surface.sheen` |
| Thin-Film Iridescence | **New** | `surface.film` |
| Subsurface Scattering (SSS) | Yes | Skin, worked out in the material |
| Screen-Space Subsurface Scattering | **New** | `Environment.skin_scatter`, in metres |
| Translucency | **New** | `surface.translucent` |
| Two-Sided Foliage Shading | **New** | `surface.translucent` |
| Transmission | **New** | `surface.glass`: clear glass that bends, tints, frosts and splits what is behind it, and `surface.translucent` |
| Multi-Scatter Energy Compensation | **New** | On any material with a `surface` |
| GGX / Microfacet BRDF | Yes |  |
| Detail Textures | **New** | `surface.relief`; it adds bumps, not colour |
| Texture Atlases | Yes | The forge packs one |
| Trim Sheets | **New** | `Trim {strips, size}`: every flat face of the mesh takes the strip of its width, along its long side at true length; a mesh whose own coordinates point into a sheet needs none |
| Tileable Textures | Yes | `forge.texture` makes seamless ones |
| Texture Bombing / Anti-Tiling | **New** | `surface.untile` |
| Stochastic Texturing | **New** | `surface.untile` |
| Decals | **New** | `Decal`, on meshes, ground and roads, standing or moving |
| Deferred Decals | Partly | The renderer is a forward one; `Decal` gives the same picture |
| Mesh Decals | **New** | What a `Decal` is drawn as: the triangles under its box |
| Wear & Tear / Edge Wear | **New** | `surface.wear`; forge `layers` can bake it |
| Weathering | **New** | `surface`: `wear`, `grime`, `wet`, `cover` |
| Grime / Dirt Masks | **New** | `surface.grime` |
| Curvature Maps | Yes | The forge bakes them, for `layers` masks |
| Wetness / Rain Puddles | **New** | `Weather` over everything outdoors; `surface.wet`, `surface.puddles` on one |
| Snow Accumulation | **New** | `Weather` lets it lie by itself; `surface.cover` on one |
| Moss / Age Layers | **New** | `surface.cover` in moss's colours |
| Procedural Materials | Yes | Veins, patches, forge textures and layers |

## Geometry & Detail

| Technique | Support | How |
|---|---|---|
| Level of Detail (LOD) | Yes | Made and chosen by the engine, by error on screen |
| HLOD (Hierarchical LOD) | **New** | `impostor.bake` on the parent of a house's parts: one stand-in for all of them, from where the difference stops showing |
| Virtual Geometry (Nanite-style) | Partly | `Environment.fine_models`: models of millions of triangles, each patch as fine as the screen shows, in the camera's view and the sun's shadows. The whole model is held in memory (no streaming), and triangles smaller than a pixel go through the usual hardware |
| Meshlets / Cluster Culling | **New** | With `fine_models`: clusters of 128 triangles, left out when out of view, turned away or, with `hide_covered`, behind something |
| GPU-Driven Rendering | Partly | With `hide_covered` the GPU makes the camera's list of draws; the CPU still gathers what there is and drops what is outside the view |
| Indirect Draw | **New** | With `hide_covered`, the camera's draws |
| Instancing | Yes | Same mesh and maps, one draw |
| Hierarchical Instanced Meshes | **New** | Instanced; a `Scatter` with a `reach` or `DrawDistance` is passed over by whole plots, the rest culled one by one |
| Impostors | **New** | `impostor.bake {entity}` takes the pictures, makes the cards and spawns the stand-in; lit and shadowed as the thing is |
| Octahedral Impostors | **New** | `impostor.bake {grid}`, and `below` for a whole sphere; else in rows, for what is seen from the side |
| Billboards | **New** | `Billboard` turns any mesh to the camera; particles always do |
| Mesh Simplification | Yes |  |
| Bevel / Chamfer Edges | Yes | Forge: `round_box` and smooth joins |
| Weighted Normals | **New** | `MeshGeometry.smooth_deg`: broad faces count for more, so a bevelled block stays flat |
| Smoothing Groups | **New** | `MeshGeometry.smooth_deg`: edges sharper than that stay edges; a forged or imported mesh keeps its own normals |
| Silhouette Detail | Yes | `forge.model`, checked by its silhouette sheet |
| Kitbashing | Yes | `forge.def` parts, joined with `{use}` |
| Modular Assets | Yes | `forge.def` |
| Frustum Culling | Yes |  |
| Occlusion Culling | **New** | `Environment.hide_covered`: exact, from this frame's own depth, with no picking by hand |
| Hi-Z Occlusion | **New** | How `hide_covered` looks things up |
| Distance Culling | **New** | `DrawDistance`, for a thing, a group or each thing of a `Scatter` |
| Streaming | **New** | `LevelInstance {near}`: whole levels come and go; their files are read ahead |
| Virtual Texturing | **New** | `picture.cut` cuts a picture of up to 65536 texels a side (or sheets side by side) into squares; `Material.texture` takes the `.mosaic` file, and only the squares in sight are read and held, as finely as they are seen, in about 70 MB for all of them. Colour pictures laid by the mesh's own coordinates; normal and height maps are held whole |
| Runtime Virtual Texturing | Partly | Each piece of a `Terrain` has its covers laid into one picture as it is made, which is all the ground costs to draw; what lies on it (decals) is drawn over. What stands on it can take on its colour (`surface.into_ground`), from the corners of the ground, not from that picture |
| Mipmapping | Yes |  |
| Texture Streaming | **New** | `Environment.texture_memory_mb`: each picture of a material is held as fine as its nearest pixel shows, within the memory given; finer levels are read in the background. A picture's first appearance still reads it whole, and the pictures of terrain, UI and sprites are always whole |

## Atmosphere & Sky

| Technique | Support | How |
|---|---|---|
| Physical Sky Atmosphere | **New** | `Environment.atmosphere` |
| Rayleigh Scattering | **New** | `atmosphere.air` |
| Mie Scattering | **New** | `atmosphere.haze` |
| Aerial Perspective | **New** | `atmosphere.aerial` |
| Height Fog | Yes | `fog_falloff`, `fog_base` |
| Exponential Height Fog | Yes |  |
| Volumetric Fog | **New** | `Environment.lit_fog`, `FogVolume`: lit by the sun, the sky and lamps past what blocks them |
| Froxel Fog | **New** | `lit_fog` is worked out in 160 cells across and 64 deep |
| God Rays / Light Shafts | Yes | `light_shafts` |
| Crepuscular Rays | Yes | `light_shafts` |
| Volumetric Clouds | **New** | `Weather`: how much, how high, tall, broad and thick; the camera can fly through |
| Cloud Shadows | **New** | `Weather`, or a drifting `cookie` on the sun |
| Sky Dome | Yes |  |
| Star Field / Night Sky | **New** | `atmosphere.stars` |
| Moonlight | **New** | `TimeOfDay.moonlight` |
| Weather System | **New** | `Weather`: clouds, rain, snow, fog, gusts, lightning and thunder, turning from one to the next |
| Rain / Snow Particles | **New** | `Weather`, kept off by roofs; `ParticleEmitter` for a place of its own |
| Wind System | Yes | `Environment.wind` |
| Dust / Haze | Yes | `atmosphere.haze`, `mist`, particles |
| Heat Shimmer | **New** | `Weather.now.heat` |

## Water

| Technique | Support | How |
|---|---|---|
| FFT Ocean | **New** | `WaterBody.waves.sea` |
| Gerstner Waves | **New** | `WaterBody.waves` |
| Water Caustics | **New** | `WaterBody.caustics` |
| Underwater Fog | **New** | `WaterBody.clarity` and `color`, once the camera is in it |
| Refraction | **New** | `WaterBody.refraction` |
| Foam | **New** | `WaterBody.foam` |
| Shoreline Waves | **New** | `WaterBody.shore`: lines of foam that roll in; the waves themselves don't steepen |
| Flow Maps | **New** | `WaterBody.flow_map`, `flow` |
| Depth-Based Water Color | **New** | `WaterBody.color`, `clarity` |
| Water Reflections | Yes | `Reflection` on still water; `WaterBody` mirrors the sky and what is on the screen |
| Wet Surfaces | **New** | `Weather`, `surface.wet` |
| Ripples | Yes | `Reflection.ripple`, `WaterBody.ripples` |

## Foliage & Nature

| Technique | Support | How |
|---|---|---|
| Foliage Wind Animation | Yes | `Sway` |
| Vertex Wind | Yes | `Sway` |
| Pivot Painter | **New** | `Sway.branches`: branches and leaves that are pieces of their own are found by themselves, and each swings about where it hangs; two deep |
| Grass Instancing | Yes | Same mesh, one draw |
| Grass Interaction | **New** | `Treads` on whoever walks: tufts with a `Sway` bend away, lie down and rise again |
| Tree Impostors | **New** | `impostor.bake` on a `Scatter`: every tree of the wood is a card from afar |
| Foliage Translucency | **New** | `surface.translucent` |
| Leaf Backlighting | **New** | `surface.translucent` |
| Alpha-to-Coverage | Yes |  |
| Dithered LOD Transition | **New** | `DrawDistance {fade}`: one version melts into the next |
| Procedural Scattering | **New** | `Scatter`: by slope, height, clumps, along a path |
| Biome Rules | **New** | `Scatter`: `on_paint` for the kind of ground, `slope_deg`, `height`, and `near` to grow by another scatter's things or keep away from them |
| Ground Cover | **New** | `Scatter {on_paint}` of tufts and flowers with `DrawDistance`, over `surface.cover` |
| Rocks & Debris Scattering | **New** | `Scatter` with `lean`, `sink` and `clumps` |
| Terrain Blending | **New** | `Terrain.paint` blends its own covers, and `surface.into_ground` blends what stands on it into it |
| Landscape Layers | **New** | `Terrain.paint` by slope, height and patches, or by hand |

## Post-Processing & Camera

| Technique | Support | How |
|---|---|---|
| HDR Rendering | Yes |  |
| Tone Mapping | Yes |  |
| ACES | **New** | `film.tone: aces` |
| Filmic Tone Curve | **New** | `film.tone: filmic` |
| AgX | **New** | `film.tone: agx` |
| Color Grading | Yes | `Environment` grade |
| LUTs | **New** | `film.lut` (.cube files) |
| Auto-Exposure / Eye Adaptation | **New** | `film.auto_exposure` |
| EV100 Exposure | **New** | `Camera.cine` with `expose` |
| Local Exposure | **New** | `film.local_exposure` |
| Bloom | Yes |  |
| Lens Flare | **New** | `film.flare` |
| Anamorphic Flare | **New** | `film.streak` |
| Depth of Field (DoF) | Yes | `Camera.depth_of_field`, or `cine` |
| Bokeh | Yes |  |
| Motion Blur | **New** | `Environment.motion_blur` |
| Per-Object Motion Blur | **New** | `Environment.motion_blur`, characters' limbs included |
| Chromatic Aberration | **New** | `film.fringe` |
| Vignette | Yes |  |
| Film Grain | **New** | `film.grain` |
| Lens Distortion | **New** | `film.distortion` |
| Sharpening | **New** | `film.sharpen` |
| Physical Camera (Aperture, Shutter, ISO) | **New** | `Camera.cine`. The shutter sets exposure; `motion_blur` sets the smear |
| Cine Camera | **New** | `Camera.cine` |
| Focal Length / Sensor Size | **New** | `cine.focal_mm`, `cine.sensor_mm` |
| Camera Shake | Yes | `CameraShake` |
| White Balance | Yes | The grade's temperature and tint |

## Anti-Aliasing & Upscaling

| Technique | Support | How |
|---|---|---|
| TAA (Temporal Anti-Aliasing) | **New** | `Environment.temporal` |
| TSR (Temporal Super Resolution) | **New** | Velay's own: `temporal` with a `render_scale` below 1 |
| DLSS | Not from the cloud | NVIDIA's SDK and an RTX card to test on |
| FSR | **New** | `Environment.sharp_scale` with `render_scale`: FSR 1's two steps, scaling up along edges and sharpening, in the engine's own shader; for later ones' frames laid over each other, `temporal` |
| XeSS | Not from the cloud | Intel's SDK, on Windows |
| MSAA | Yes |  |
| FXAA | Yes | A filter of its kind |
| SMAA | **New** | `Environment.fine_edges`, with `edge_samples` 1; without the search for diagonals |
| Temporal Reprojection | **New** | In `temporal` |
| Jitter | **New** | In `temporal` |
| Motion Vectors | **New** | For meshes, limbs, blend shapes, wind and the camera; not particles or splats |
| Dynamic Resolution | **New** | `Environment.frame_ms`: drawn smaller while the GPU takes longer than that |
| Frame Generation | Not from the cloud | Vendor SDKs and their cards |

## Animation & Characters

| Technique | Support | How |
|---|---|---|
| Skeletal Animation | Yes | `Animator` |
| Control Rig | **New** | `BoneControls`: bones turned, moved, aimed or linked, over any clip; no graph editor |
| IK (Inverse Kinematics) | **New** | `Reach`: any limb of two bones |
| Full-Body IK | **New** | `Reach {lean, crouch}`: the back bends and the knees go down to bring a hand there, over feet that stay where they are |
| Foot IK / Foot Placement | **New** | `FootPlant` |
| Motion Matching | **New** | `MotionMatch`: ten times a second the best-fitting frame of a figure's clips |
| Animation Blending | Yes | `Animator.blend_to`, `mix` |
| Blend Spaces | **New** | `BlendSpace`, in one or two dimensions |
| State Machines | **New** | `AnimationStates` |
| Root Motion | **New** | `RootMotion` |
| Motion Warping | **New** | `RootMotion {warp}` |
| Procedural Animation | Yes | Forge gaits, `HeadLook`, `Sway`, `Squash` |
| Additive Animation | **New** | `AnimationLayers`, with `additive`; layers for some bones only as well |
| Ragdoll | **New** | `Ragdoll`: joints held at their lengths, over anything solid |
| Physical Animation | **New** | `Ragdoll {hold}`: muscles that hold a clip against pushes and what is solid |
| Cloth Simulation | **New** | `Cloth`: flags, capes, curtains and table cloths, in the wind and over what they meet |
| Hair / Groom | Yes | The forge grows hair as meshes |
| Strand Hair | **New** | `forge.strands` grows hair or fur strand by strand from any model; `Worn` and `BoneSprings` move it. Clumps swing, single strands follow theirs |
| Facial Animation | Yes | `Expression` |
| Blend Shapes / Morph Targets | Yes | `MorphWeights` |
| Eye Shading | **New** | `surface.eye`: a bent-in iris under a bulging cornea, pupil, slit, reddened white |
| Skin Shading | Yes |  |
| Secondary Motion | **New** | `BoneSprings` for tails, ears and braids; `Sway` and `Squash` |
| Retargeting | **New** | `Animator {clips}` plays another file's clips; bones are matched by name |

## Enemies & Character AI

(Not counted in the table at the top. [ai.md](ai.md) tells how to use them.)

| Technique | Support | How |
|---|---|---|
| Navigation Mesh | **New** | Made by itself from what is solid and stays put, for each size of walker; `ai.map` draws it |
| Pathfinding | **New** | `NavAgent {target or goal}`; `NavArea` marks ground to avoid, `NavLink` a leap |
| Crowds | **New** | Agents step round one another |
| Sight and Hearing | **New** | `Senses {notices}`; walls hide, and `Awareness` remembers where it last saw someone |
| Behavior Trees | **New** | `Brain {tree}`, in JSON, with `like` to share one among a squad |
| Swimming and Flying Paths | **New** | `NavAgent {through: "air"}` or `"water"` |

## VFX & Physics

| Technique | Support | How |
|---|---|---|
| Particle Systems | Yes | `ParticleEmitter` |
| GPU Particles | Yes | Moved on the GPU, with no state kept |
| Niagara-style VFX | **New** | `ParticleEmitter`: `swirl`, `pulls`, `floor`, `split`, `surface_of`, `solid`, `over_life`; and `Trail`. Set by numbers, no graph of modules |
| Flipbook Textures | **New** | `ParticleEmitter {picture}` plays a sheet, each frame blended into the next; `SpriteAnimation` for sprites |
| Soft Particles | Yes |  |
| Fluid Simulation | **New** | `Liquid`: water, honey or lava in drops that pour, splash, settle and run round colliders; nothing floats in it yet |
| Smoke / Fire Simulation | **New** | `Smoke`: gas in a grid that rises, curls, blows with the wind and parts round what is in its way, lit by sun and sky; `fire` makes it burn |
| Destruction | **New** | `Breakable`: goes to pieces when it is hit hard enough, or when told to |
| Fracture | **New** | `Breakable {pieces, inside}`: cut as the game runs, finer where it was hit |
| Rigid Body Physics | Yes | `RigidBody` |
| Vehicle Physics | **New** | `Vehicle`: springs, grip, steering, a driver that follows a road |
| Soft Body | **New** | `SoftBody` makes any closed mesh jelly, cushion or rubber |
| Debris | **New** | The pieces of a `Breakable`, gone after `lasts` seconds; `Lifetime` for others |
| Impact Effects | **New** | `Impact`: particles, sound, shake and hit stop where something is hit |
| Screen-Space Effects | Yes | SSAO, light shafts, film |

## Game Feel

| Technique | Support | How |
|---|---|---|
| Hit Stop | Yes | `HitStop` |
| Screen Shake | Yes | `CameraShake` |
| Camera Lag / Smoothing | Yes | `FollowCamera.smoothing`; `dead_zone` is new |
| Camera Look-Ahead | **New** | `FollowCamera.look_ahead` |
| Coyote Time | Yes | `CharacterController` |
| Input Buffering | Yes | `CharacterController`, for jumps |
| Animation Canceling | **New** | `AnimationStates`: `after` and `before` say when, and the pose carries over |
| Juice | By hand | `Squash`, `HitStop`, `CameraShake`, particles, rumble |
| Haptics / Rumble | Yes |  |
| Responsive Controls | Yes | Late and early jumps count |
| Easing Curves | **New** | Six more for `Tween`: `back_in`, `back_in_out`, `sine`, `expo_out`, `elastic_out`, `bounce_out` |
| Squash & Stretch | **New** | `Squash` |
| Anticipation | **New** | `Tween` with `back_in` |
| Follow-Through | **New** | `Tween` with `elastic_out`; `Squash` wobbles to rest |

## Audio

| Technique | Support | How |
|---|---|---|
| Spatial Audio | Yes | `AudioSource {spatial}` |
| HRTF | **New** | `AudioListener {headphones}`: a modelled head and ears (delay, shadow and the echoes of the ear's folds), the same for everybody, not measured ones |
| Occlusion / Obstruction | **New** | `AudioSource {occlusion}`: colliders in the way muffle it; the room still hears it |
| Reverb Zones | **New** | `AudioSpace` |
| Convolution Reverb | **New** | `AudioSpace {impulse}` |
| Ambisonics | **New** | `AudioSource {ambisonic}` plays a first-order AmbiX WAV around the listener, who can turn in it |
| Procedural Audio | **New** | `AudioSource {synth}`: tones, slides, notes, filtered noise, seamless loops |
| Adaptive Music | **New** | `MusicScore`: layers in step, brought in and out by `intensity` |
| Dynamic Mixing | **New** | `AudioMix`: buses that duck for one another; a looping source follows its volume and pitch |
| Footstep Surface Detection | **New** | `Footsteps` and `Underfoot`; a made step for each ground without a recording |
| Doppler Effect | **New** | `AudioSource {doppler}` |
| Ambient Soundscapes | **New** | `Ambience` scatters sounds around the listener |

## World Building

| Technique | Support | How |
|---|---|---|
| World Partition / Streaming | **New** | `level.partition` cuts a world into squares that come as the camera nears |
| Open World Streaming | **New** | `LevelInstance {near, a_tick}`: files and the meshes in them are read before they are wanted, and a level can come in a share of its entities a tick. `level.partition {ground}` cuts the ground into squares too, up to 8192 heights a side, with a coarse one behind them. A model is still sent to the GPU, and a square's collider built, within the frame or tick it comes in |
| Procedural Content Generation (PCG) | **New** | `layout.make`: rules that build on each other (along a road, a grid, a ring, round a yard, from every place of an earlier rule) lay out levels, meshes or any components, and again from another seed; `Terrain`, `Road`, `Scatter` from a seed. It runs while you build, not while the game does |
| Data Layers | **New** | `LevelInstance {layer}` is there while a `Layers {active}` has it; `level.partition {layers}` cuts a world so by tags |
| Level Instances | **New** | `LevelInstance` and `level.save`; they nest |
| Landscape Sculpting | **New** | `Terrain.strokes`: raise, flatten, smooth, roughen, paint; and erosion |
| Spline Tools | **New** | `Spline`, `FollowSpline`, `Road` and `Scatter {along}` |
| Road Generation | **New** | `Road`: laid on the ground, cut into it, with lines |
| Set Dressing | By hand | `world.apply_ops`, checked with `view.capture` |
| Environmental Storytelling | By hand |  |
| Composition | By hand | `view.capture` shows an agent the frame |
| Leading Lines | By hand |  |
| Value Hierarchy | By hand | `view.capture` |
| Color Scripting | By hand | `TimeOfDay`, `film.lut` and the grade, scene by scene |
| Silhouette Readability | By hand | `forge.model` returns a silhouette sheet |
| Scale Reference | By hand | Everything is in metres; `forge.humanoid` makes a person |
| Clutter / Props | Yes | `forge.model` |

## Performance

| Technique | Support | How |
|---|---|---|
| Frame Budget | Yes | Reported with the frame's timings |
| GPU Profiling | Yes | Each stage of a frame is timed |
| Draw Call Batching | Yes |  |
| Async Compute | Not yet | wgpu has one queue |
| Shader Caching | **New** | Games keep what the driver compiled beside their save, `velay play` under `.velay/hot/`: on Linux, Windows with Vulkan, and Android; Apple's and Direct3D's drivers do by themselves |
| PSO Precaching | **New** | The scene's pipelines a game drew with are listed, and made on threads of their own at its next start; an export takes along the list from `velay play`, for a player's first start |
| Variable Rate Shading | Not yet |  |
| Overdraw Reduction | Yes |  |
| Memory Streaming | **New** | Levels out of reach are taken out; `Environment.texture_memory_mb` and `model_memory_mb` bound what pictures and models take, and what isn't seen goes first |
| Bindless Rendering | Not yet |  |
| Render Graph | Not yet |  |
