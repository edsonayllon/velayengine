//! Tool definitions: the descriptions and JSON schemas agents see for every `forge.*` method.
//! Agents only know what these say, so each one states units, defaults and an example.

use serde_json::{Value, json};
use velay_core::ToolDef;

/// The `preview` flag of methods whose result carries a lookdev sheet (added by the engine).
fn preview_schema() -> Value {
    json!({
        "type": "boolean",
        "default": true,
        "description": "Return a lookdev contact sheet (front/side/back/three-quarter under a fixed studio rig, metric grid, part names, \
    silhouette, base colour, normal, roughness, AO and curvature) as images, plus measures (bounds per part, height, height in heads, \
    triangles, texel density) and asset lint in warnings. false skips the picture (faster)."
    })
}

fn spawn_schema() -> Value {
    json!({
        "type": "object",
        "description": "Optional: also place the result in the world. Spawns the entity, or updates its MeshRenderer if it exists.",
        "properties": {
            "name": {"type": "string", "description": "Entity name, e.g. \"urn_1\"."},
            "transform": {"type": "object", "description": "A Transform component: {translation:[x,y,z], rotation:[pitch,yaw,roll] degrees or quaternion, scale}."}
        },
        "required": ["name"]
    })
}

fn material_schema() -> Value {
    json!({
        "type": "object",
        "description": "Surface look. Applies to the node's subtree unless a descendant sets its own.",
        "properties": {
            "color": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 4, "description": "Linear RGB(A) 0..1. Keep below 0.93 (no clean white)."},
            "roughness": {"type": "number", "minimum": 0, "maximum": 1, "default": 0.7},
            "metallic": {"type": "number", "minimum": 0, "maximum": 1, "default": 0},
            "name": {"type": "string", "description": "Material name in the file; same name = same material."},
            "texture": {"description": "Painterly texture that supplies the color: forge.texture params like {\"preset\":\"wool\",\"size\":256} or a project PNG path.", "type": ["object", "string"]},
            "emissive": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3, "description": "Light the surface gives out itself (linear RGB): a lamp's glass, a glowing sphere."},
            "alpha_cutoff": {"type": "number", "minimum": 0, "maximum": 1, "description": "Cut out texels whose alpha is below this (cards of leaves, flowers): give the texture an alpha channel."},
            "preset": {"type": "string", "enum": ["stone", "earth", "bark", "grass", "skin", "linen"],
                "description": "A finished starting look: base colour, roughness and layers (umber grime in cavities, lighter wear on edges, a mottle). \
    Fields you set win; your own layers go on top. Presets and layers are baked, so use them on sdf parts."},
            "layers": {"type": "array", "description": "Coats over the base, bottom to top, each painted where its mask says, baked into the part's \
    base colour and ORM maps (sdf parts; baking turns on by itself). Each: {color?:[r,g,b] linear, texture? (like material.texture), roughness?, \
    metallic?, opacity? 0..1, mask:{curvature?:[lo,hi] (-1 crease..1 ridge; edges [0.15,0.6]), ao?:[lo,hi] (0 hemmed in..1 open; cavities [0.9,0.55]), \
    up?:[lo,hi] (-1..1 facing up; tops [0.4,0.8]), height?:[lo,hi] (detail height -1..1), y?:[lo,hi] (metres), noise?:{frequency,octaves,seed,range:[lo,hi]}}}. \
    Ranges ramp 0 at lo to 1 at hi; reverse them to invert. Mask keys multiply. Example moss on top of stone: \
    {\"color\":[0.1,0.16,0.04],\"roughness\":0.95,\"mask\":{\"up\":[0.35,0.75],\"noise\":{\"frequency\":4,\"range\":[0.4,0.6]}}}",
                "items": {"type": "object"}}
        }
    })
}

fn vec3() -> Value {
    json!({"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3})
}

fn sdf_defs() -> Value {
    let node = json!({"$ref": "#/$defs/node"});
    let child = json!({"$ref": "#/$defs/node", "description": "The node this one modifies."});
    let children = json!({"type": "array", "items": node, "minItems": 1});
    let k = json!({"type": "number", "default": 0, "description": "Smoothing radius in meters (0 = hard CSG; 0.02-0.1 blends organically)."});
    json!({
        "node": {
            "type": "object",
            "description": "An SDF node. Primitives are centred on the origin, Y up, meters. Any node may carry \"material\". \
    Or a reusable part: {\"use\": \"<def>\", ...its params, material?} (forge.defs lists them; forge.def saves your own).",
            "properties": {
                "type": {"type": "string", "enum": ["sphere", "box", "round_box", "capsule", "cylinder", "cone", "torus", "ellipsoid",
                    "union", "subtract", "intersect", "transform", "mirror", "polar", "twist", "bend", "noise", "detail", "round", "shell"]},
                "use": {"type": "string", "description": "Instead of type: a def's name; its params go beside it."},
                "count": {"type": "integer", "description": "polar: copies of the child around Y (model one copy on +Z)."},
                "material": material_schema(),
                "radius": {"type": "number", "description": "sphere/cylinder/cone/torus radius (default 0.5), capsule radius at a (0.25), round_box corner radius (0.05), round inflation."},
                "radius_b": {"type": "number", "description": "capsule: radius at b (tapers from a to b)."},
                "size": {"description": "box/round_box full size [x,y,z] (default [1,1,1]).", "type": "array", "items": {"type": "number"}},
                "a": vec3(), "b": vec3(),
                "height": {"type": "number", "description": "cylinder/cone height (default 1); cone base at -h/2, tip at +h/2."},
                "tube": {"type": "number", "description": "torus tube radius (default 0.15); the torus lies in XZ."},
                "radii": {"description": "ellipsoid radii [x,y,z].", "type": "array", "items": {"type": "number"}},
                "children": children,
                "k": k,
                "child": child,
                "translate": vec3(),
                "rotate": {"type": "array", "items": {"type": "number"}, "description": "transform: Euler degrees [pitch, yaw, roll]."},
                "scale": {"type": "number", "description": "transform: uniform scale (default 1)."},
                "axis": {"type": "string", "enum": ["x", "y", "z"], "description": "mirror: the child's +axis half is reflected to -axis."},
                "degrees_per_meter": {"type": "number", "description": "twist (around Y) / bend (XY plane around Z) rate."},
                "amplitude": {"type": "number", "description": "noise: displacement in meters (default 0.02). detail: how far the pattern raises (+) or cuts (-) the surface (default 0.004)."},
                "frequency": {"type": "number", "description": "noise: features per meter (default 4). detail: default 12."},
                "octaves": {"type": "integer", "description": "noise/detail octaves 1-8 (default 3; detail 4)."},
                "seed": {"type": "integer"},
                "pattern": {"type": "string", "enum": ["fbm", "ridged", "cells", "strokes", "fibers", "pores"],
                    "description": "detail: fbm rolling bumps (worn stone, plaster); ridged sharp crests (veins); cells cracks and joints; \
    strokes long marks along grain (chisel, adze); fibers fine crests along grain (wood, linen, bark); pores small pits. A detail node is \
    NOT meshed: it is baked into the part's normal and AO maps, so millimetre detail on centimetre voxels costs nothing at run time."},
                "grain": {"type": "array", "items": {"type": "number"}, "description": "detail: direction strokes and fibers run (default [0,1,0])."},
                "width": {"type": "number", "description": "detail: crack width (cells) or pit size (pores) as a share of a cell (default 0.08)."},
                "thickness": {"type": "number", "description": "shell wall thickness."}
            },
            "required": ["type"]
        }
    })
}

/// Every forge method's definition.
pub fn tools() -> Vec<ToolDef> {
    let mut t = vec![
        ToolDef::new(
            "forge.model",
            "Model a static mesh from parts and write assets/forge/<name>.glb (one glTF material per part material). \
Each part is an SDF tree (CSG of primitives with smooth blending, mirror, twist/bend, noise), meshed with surface nets, \
or an explicit generator: lathe (revolve a [radius,y] profile), loft (through cross-sections), sweep (a circle or polygon along a curve), \
extrude (a [x,z] polygon up by height). Identical requests reuse the existing file. Returns {path, mesh_renderer, triangles, bounds, ...}. \
Example: {\"name\":\"urn\",\"resolution\":96,\"triangle_budget\":8000,\"parts\":[{\"sdf\":{\"type\":\"union\",\"k\":0.04,\"children\":[\
{\"type\":\"ellipsoid\",\"radii\":[0.3,0.36,0.3]},{\"type\":\"transform\",\"translate\":[0,0.38,0],\"child\":{\"type\":\"torus\",\"radius\":0.13,\"tube\":0.035}}]},\
\"material\":{\"color\":[0.45,0.22,0.1],\"roughness\":0.8,\"texture\":{\"preset\":\"red_earth\"}}},\
{\"lathe\":{\"profile\":[[0,0],[0.18,0],[0.2,0.06],[0,0.06]]},\"transform\":{\"translate\":[0,-0.42,0]}}],\"spawn\":{\"name\":\"urn_1\",\"transform\":{\"translation\":[0,0.42,0]}}}",
            json!({
                "type": "object",
                "$defs": sdf_defs(),
                "properties": {
                    "name": {"type": "string", "description": "Output name: letters, digits, _ or -. Writes assets/forge/<name>.glb."},
                    "parts": {"type": "array", "description": "Geometry parts; each has exactly one of sdf/lathe/loft/sweep/extrude.", "items": {
                        "type": "object",
                        "properties": {
                            "sdf": {"$ref": "#/$defs/node"},
                            "lathe": {"type": "object", "properties": {
                                "profile": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}, "description": "[[radius, y], ...] bottom to top."},
                                "segments": {"type": "integer", "default": 32},
                                "sharp_angle": {"type": "number", "default": 35, "description": "Profile corners sharper than this (degrees) get hard edges."}
                            }, "required": ["profile"]},
                            "loft": {"type": "object", "properties": {
                                "sections": {"type": "array", "items": {"type": "object", "properties": {
                                    "center": vec3(), "radius": {"type": "number"}, "radii": {"type": "array", "items": {"type": "number"}, "description": "[rx, rz] ellipse"},
                                    "points": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}, "description": "closed polygon [[x,z],...]"},
                                    "rotate": {"type": "number", "description": "degrees about Y"}}}},
                                "segments": {"type": "integer", "default": 32}, "caps": {"type": "boolean", "default": true}
                            }, "required": ["sections"]},
                            "sweep": {"type": "object", "properties": {
                                "path": {"type": "array", "items": vec3(), "description": "Points the smooth curve passes through."},
                                "radius": {"type": "number", "default": 0.05}, "radius_end": {"type": "number"},
                                "profile": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}, "description": "Optional polygon [[x,y],...] scaled by radius (default 1 when given)."},
                                "segments": {"type": "integer", "default": 32}, "steps_per_segment": {"type": "integer", "default": 8},
                                "caps": {"type": "boolean", "default": true}, "closed": {"type": "boolean", "default": false}
                            }, "required": ["path"]},
                            "extrude": {"type": "object", "properties": {
                                "polygon": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}, "description": "[[x,z],...] floor outline"},
                                "height": {"type": "number", "default": 1}
                            }, "required": ["polygon"]},
                            "cards": {"type": "object", "description": "Flat cut-out cards (leaves, flowers): each quad shows its material's whole picture once, two-sided; never decimated. Give the material an alpha_cutoff.", "properties": {
                                "quads": {"type": "array", "items": {"type": "object", "properties": {"at": vec3(), "size": {"type": "array", "items": {"type": "number"}, "description": "[width, height] m"}, "rotate": {"type": "array", "items": {"type": "number"}, "description": "Euler degrees [pitch,yaw,roll]"}}, "required": ["at", "size"]}},
                                "two_sided": {"type": "boolean", "default": true}
                            }, "required": ["quads"]},
                            "material": material_schema(),
                            "transform": {"type": "object", "properties": {"translate": vec3(), "rotate": {"type": "array", "items": {"type": "number"}, "description": "Euler degrees [pitch,yaw,roll]"}, "scale": {"type": "number"}}}
                        }
                    }},
                    "sdf": {"$ref": "#/$defs/node", "description": "Shorthand for one SDF part."},
                    "material": material_schema(),
                    "resolution": {"type": "integer", "default": 96, "minimum": 16, "maximum": 512, "description": "Voxels along the longest side of each SDF part."},
                    "voxel_size": {"type": "number", "description": "Voxel edge in meters (overrides resolution)."},
                    "triangle_budget": {"type": "integer", "description": "Decimate to at most this many triangles in total."},
                    "uv_scale": {"type": "number", "default": 1, "description": "Texture repeats per meter on every part: SDF parts are box-mapped; lathe, loft and sweep get u around (whole repeats, no seam) and v along; extrude walls are unrolled. A texture on geometry that cannot show it is reported in the result's warnings."},
                    "bake": {"description": "Bake SDF parts' full field (detail nodes included) into normal and AO maps over a unique UV atlas: \
            true, false, or {texel_density (px per m, default 512), max_size (default 2048)}. Default: on for SDF parts with detail nodes. \
            The result's info.bake lists each baked part's map size, density and charts.",
                        "oneOf": [{"type": "boolean"}, {"type": "object", "properties": {"texel_density": {"type": "number"}, "max_size": {"type": "integer"}}}]},
                    "defs": {"type": "array", "items": {"type": "object"}, "description": "Defs for this request only: [{def, params, body}] (see forge.def)."},
                    "spawn": spawn_schema(),
                    "preview": preview_schema()
                },
                "required": ["name"]
            }),
        ),
        ToolDef::new(
            "forge.texture",
            "Paint a seamless painterly albedo texture (layered noise ground, brush strokes in a palette, warm grime) and write \
assets/forge/<name>.png. Use it as Material.texture (\"texture\": \"assets/forge/<name>.png\") or inside forge.model materials. \
Presets: umber_stone, red_earth, wool, linen, skin, bark, eden_green, bronze, gold, hair_dark. \
Example: {\"name\":\"courtyard_stone\",\"preset\":\"umber_stone\",\"size\":512,\"scale\":4,\"strokes\":{\"angle\":20,\"length\":0.15,\"strength\":0.6},\"grime\":0.4,\"seed\":7}",
            json!({
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Writes assets/forge/<name>.png."},
                    "size": {"type": "integer", "default": 512, "minimum": 16, "maximum": 2048},
                    "preset": {"type": "string", "default": "umber_stone", "enum": ["umber_stone", "red_earth", "wool", "linen", "skin", "bark", "eden_green", "bronze", "gold", "hair_dark"]},
                    "palette": {"type": "array", "items": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}, "description": "Linear RGB colors dark→light; overrides preset."},
                    "scale": {"type": "integer", "default": 4, "description": "Noise features across the texture."},
                    "contrast": {"type": "number", "default": 0.8},
                    "strokes": {"type": "object", "properties": {
                        "angle": {"type": "number", "default": 30, "description": "degrees"},
                        "angle_jitter": {"type": "number", "default": 25},
                        "length": {"type": "number", "default": 0.12, "description": "fraction of texture width"},
                        "width": {"type": "number", "default": 0.025, "description": "fraction of texture width"},
                        "strength": {"type": "number", "default": 0.55, "description": "0 = none, 1 = opaque"},
                        "density": {"type": "number", "default": 1}
                    }},
                    "grime": {"type": "number", "default": 0.35, "minimum": 0, "maximum": 1},
                    "seed": {"type": "integer", "default": 0}
                },
                "required": ["name"]
            }),
        ),
        ToolDef::new(
            "forge.portrait_check",
            "Check a portrait for forge.humanoid's portrait (the hero face tier) before forging: returns the image with \
the eye and mouth points, the eye line and the face region it would paint drawn on, plus notes (tilted eyes, a face too \
small, a region running off the image). Any project image works: an artist's commission, a scan, or any image model's \
output (or forge.generate text_to_image). Look at the overlay, nudge the points, and check again until the crosses sit on \
the pupils and the lip line. Then add the shape points (cheekbones, cheeks, jaw, chin, nose, mouth_corners, lips, \
eye_corners; yellow) so the sculpt's bone structure is fitted to the painting: the sculpt as it will be forged is drawn in \
cyan, its outline and the same points. Check until the cyan outline hugs the painted face. Returns the fitted `face` (copy \
it into forge.humanoid's face to nudge a value), fit_notes for points the sculpt can't reach, and skin_sample (the painting's \
skin at the olive preset's lightness, its light and varnish included: a reference for forge.humanoid's skin, not a \
measurement). The portrait's overall cast is divided out when it paints, so the face keeps the skin you choose. Best input: a frontal, upright head with level eyes \
and the face uncovered. \
Example: {\"image\":\"art/hero.png\",\"eyes\":[[0.40,0.38],[0.60,0.38]],\"mouth\":[0.5,0.55],\"jaw\":[[0.33,0.56],[0.67,0.56]],\"chin\":[0.5,0.68]}",
            json!({
                "type": "object",
                "properties": portrait_properties(json!({
                    "sex": {"description": "male, female or 0..1, as the humanoid will be forged (it shapes the face)."},
                    "age": {"type": "number", "description": "Years, as the humanoid will be forged."},
                    "face": face_schema()
                })),
                "required": ["image", "eyes", "mouth"]
            }),
        ),
        ToolDef::new(
            "forge.def",
            "Save a reusable, parametric part to the project's forge/lib/<def>.json, so every later forge request can \
{\"use\": \"<def>\", ...params} it (and so can other agents on this project). In body, \"$name\" takes a parameter's value as is; any other \
string with $ is arithmetic (\"$height * 0.5 + 0.1\": + - * /, parentheses). A body is usually an SDF node and may use other defs. \
The def is expanded with its defaults and compiled before saving; a broken one is refused. {def, delete: true} removes one. \
Example: {\"def\":\"post\",\"doc\":\"A fence post\",\"params\":{\"height\":1.2,\"r\":0.05},\
\"body\":{\"type\":\"transform\",\"translate\":[0,\"$height / 2\",0],\"child\":{\"type\":\"cylinder\",\"radius\":\"$r\",\"height\":\"$height\"}}}",
            json!({
                "type": "object",
                "properties": {
                    "def": {"type": "string", "description": "Name: letters, digits, _ or -."},
                    "doc": {"type": "string", "description": "What it is, its frame (where the origin sits, which way it faces) and what each param does."},
                    "params": {"type": "object", "description": "Parameter names and default values."},
                    "body": {"description": "The JSON the def expands to."},
                    "delete": {"type": "boolean"}
                },
                "required": ["def"]
            }),
        ),
        ToolDef::new(
            "forge.fit",
            "Fit the numbers of a forge.model request to the silhouette in a reference image (the user's own photo, drawing or \
portrait, in the project). You choose the structure and which numbers are free (JSON pointers into params, with ranges); \
Nelder-Mead finds the values whose outline best matches the reference from the given view, comparing shapes framed by their \
bounds (proportions, not placement or distance). Returns params ready for forge.model, each fitted value (flagged when it hits \
its range), the score before and after, and a before | after | reference image with the reference outline in red. It writes \
nothing. The reference mask is the image's alpha or the subject against its border colour (mask: auto|alpha|dark|light). \
Example: {\"params\":{\"name\":\"jar\",\"parts\":[{\"lathe\":{\"profile\":[[0,0],[0.2,0],[0.25,0.3],[0.1,0.5],[0,0.5]]}}]},\
\"reference\":\"refs/jar.png\",\"view\":\"front\",\"free\":[{\"path\":\"/parts/0/lathe/profile/2/0\",\"min\":0.1,\"max\":0.4},\
{\"path\":\"/parts/0/lathe/profile/3/1\",\"min\":0.35,\"max\":0.7}]}",
            json!({
                "type": "object",
                "properties": {
                    "params": {"type": "object", "description": "The forge.model request to fit (uses of defs are fine)."},
                    "reference": {"type": "string", "description": "Project path of the reference image (PNG, JPEG or WebP)."},
                    "mask": {"type": "string", "enum": ["auto", "alpha", "dark", "light"], "default": "auto",
                        "description": "How to find the subject: alpha, or pixels unlike the border colour (auto), or darker / lighter than it."},
                    "view": {"description": "front (looking at the asset's face; assets face -Z), back, side/right, left, or {eye, target, fov} in the model's space.",
                        "oneOf": [{"type": "string"}, {"type": "object"}]},
                    "free": {"type": "array", "description": "[{path, min?, max?}]: JSON pointers to numbers in params (default range +-50%). 1 to 12.",
                        "items": {"type": "object", "properties": {"path": {"type": "string"}, "min": {"type": "number"}, "max": {"type": "number"}}, "required": ["path"]}},
                    "iterations": {"type": "integer", "default": 120, "description": "Candidate builds to try at most (10..600)."}
                },
                "required": ["params", "reference", "free"]
            }),
        ),
        ToolDef::new(
            "forge.defs",
            "List every reusable part this project can use: built-ins (column, lock, curl, lid, block) and the project's own \
(forge/lib), with docs and parameters. Example: {}",
            json!({"type": "object", "properties": {}}),
        ),
        ToolDef::new(
            "forge.list",
            "List everything forged in this project with the params that made it, so you can re-forge with tweaks \
(call the same method with the same name and changed params; the file is rewritten in place). \
Example: {} or {\"method\":\"forge.humanoid\"}",
            json!({
                "type": "object",
                "properties": {"method": {"type": "string", "description": "Only entries made by this method, e.g. \"forge.model\"."}}
            }),
        ),
    ];
    t.extend(more_tools());
    t.extend(provider_tools());
    t.extend(splat_tools());
    t
}

/// A portrait's image and landmarks (shared by forge.humanoid's portrait and forge.portrait_check),
/// plus `extra` properties.
fn portrait_properties(extra: Value) -> Value {
    let pair =
        |d: &str| json!({"type": "array", "items": {"type": "array", "items": {"type": "number"}}, "description": d});
    let mut p = json!({
        "image": {"type": "string", "description": "Project path of the image (PNG or JPEG)."},
        "eyes": pair("Eye centres as image fractions (x right, y down), the viewer's left eye first."),
        "mouth": {"type": "array", "items": {"type": "number"}, "description": "The centre of the lip line, as an image fraction."},
        "cheekbones": pair("Shape point: the face's edge at its widest across the cheekbones, left and right."),
        "cheeks": pair("Shape point: the face's edge level with the bottom of the nose, left and right (gaunt or full)."),
        "jaw": pair("Shape point: the angles of the jaw, left and right."),
        "chin": {"type": "array", "items": {"type": "number"}, "description": "Shape point: the bottom of the chin."},
        "nose": pair("Shape point: the outer edges of the nostril wings, left and right."),
        "mouth_corners": pair("Shape point: the corners of the mouth, left and right."),
        "lips": pair("Shape point: the top edge of the upper lip, then the bottom edge of the lower lip, at the centre."),
        "eye_corners": pair("Shape point: four points, the viewer's left eye's outer then inner corner, then the right eye's inner then outer.")
    });
    if let (Some(p), Some(e)) = (p.as_object_mut(), extra.as_object()) {
        p.extend(e.clone());
    }
    p
}

/// forge.humanoid's `face`.
fn face_schema() -> Value {
    let v = |d: &str| json!({"type": "number", "minimum": -1, "maximum": 1, "default": 0, "description": d});
    json!({"type": "object", "description": "Face shape, each -1..1 (0 = the sculpt for this sex and age). Fitted from a portrait's shape points when it has any; values set here win over the fit.", "properties": {
        "face_length": v("Eyes to mouth, ±12%."),
        "chin": v("Mouth to the bottom of the chin, ±15%."),
        "cheekbones": v("Width across the cheekbones, ±12%."),
        "cheeks": v("Gaunt (-1) to full (+1) under the cheekbones."),
        "jaw": v("Width at the angles of the jaw, ±18%."),
        "nose_width": v("Across the nostril wings, ±20%."),
        "nose_length": v("Eye line to the bottom of the nose, ±15%."),
        "mouth_width": v("Corner to corner, ±15%."),
        "lips": v("Thin (-1) to full (+1), ±35% thickness."),
        "eyes": v("The lids' opening: ±12% wide, ±25% tall.")
    }, "additionalProperties": false})
}

fn more_tools() -> Vec<ToolDef> {
    vec![
        ToolDef::new(
            "forge.humanoid",
            "Forge a rigged, clothed human character as assets/forge/<name>.glb: a sculpted body (anatomical masses) and head (skull, \
brow ridge, eye sockets with lids and textured eyes, nose with nostrils, philtrum, lips, cheekbones, jaw, ears) with a hand-painted face \
(warm cheeks, darker lids and lash lines, lip colour, brows, beard shadow), sculpted hair (curly spiral locks, wavy or long flowing strands, \
short clumps) framing the face at a real hairline, beards, garments, face blend shapes as glTF morph targets (blink, smile, wonder, sorrow, \
speak_a, speak_o, look_down), skin weights on the standard 21-bone \
skeleton (hips, spine, chest, neck, head, shoulder/upper_arm/lower_arm/hand _l/_r, thigh/shin/foot/toes _l/_r; Y up, faces -Z, \
right is +X; the mesh is bound in an A-pose with arms 40 deg out, and the file rests in rest_pose, default the idle stance) and procedural clips: idle (contrapposto, breathing), walk and run \
(in place: move the entity at the clip's speed, default walk 1.25 m/s), turn_left/turn_right (90 deg; rotate the entity when done), \
point, kneel, raise_arms, lie_down, lying (loop), wake_up (lying -> sitting up -> one knee -> standing), sit (down onto the ground), look_around, talk (loop; pair with Expression.talking). Face blend shapes are driven by an Expression component ({\"Expression\":{\"weights\":{\"wonder\":0.8}}}). Spawning adds an Animator playing idle. Takes 1-10 s. \
Example: {\"name\":\"hero\",\"height\":1.8,\"sex\":\"male\",\"build\":0.55,\"muscle\":0.6,\"age\":30,\"skin\":\"red_earth\",\
\"hair\":{\"style\":\"curly\",\"beard\":\"short\"},\"clothing\":[{\"kind\":\"loincloth\"}],\"spawn\":{\"name\":\"hero\",\"transform\":{\"translation\":[0,0,0]}}}",
            json!({
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Writes assets/forge/<name>.glb."},
                    "height": {"type": "number", "default": 1.78, "description": "Standing height in meters."},
                    "sex": {"description": "\"male\", \"female\", or 0..1 to blend proportions.", "type": ["string", "number"], "default": "male"},
                    "build": {"type": "number", "default": 0.5, "minimum": 0, "maximum": 1, "description": "0 slender, 0.5 athletic, 1 heavy."},
                    "muscle": {"type": "number", "default": 0.5, "minimum": 0, "maximum": 1, "description": "Muscle definition."},
                    "age": {"type": "number", "default": 30, "description": "Years; hair greys past ~45."},
                    "head_size": {"type": "number", "default": 1.0, "description": "Head scale multiplier (1 = ~7.7 heads tall)."},
                    "skin": {"description": "Preset (red_earth, olive, umber, deep, fair) or linear [r,g,b].", "type": ["string", "array"], "default": "red_earth"},
                    "hair": {"type": "object", "properties": {
                        "style": {"type": "string", "enum": ["none", "short", "curly", "wavy", "long"], "default": "short", "description": "curly: packed spiral locks; wavy: to the jaw; long: past the shoulders, parted, behind the ears."},
                        "beard": {"type": "string", "enum": ["none", "short", "full"], "default": "none"},
                        "color": {"type": "array", "items": {"type": "number"}, "description": "Linear RGB; default warm near-black brown."}
                    }},
                    "clothing": {"type": "array", "description": "Layers, inner first.", "items": {"type": "object", "properties": {
                        "kind": {"type": "string", "enum": ["robe", "tunic", "loincloth", "cloak"]},
                        "color": {"type": "array", "items": {"type": "number"}, "description": "Linear RGB."},
                        "hem": {"type": "number", "description": "Hem height as a fraction of body height (robe 0.06, tunic 0.33, cloak 0.12)."},
                        "sleeves": {"type": "number", "description": "Sleeve length 0..1 of the arm (robe 0.72, tunic 0.25, 0 sleeveless)."},
                        "belt": {"type": "boolean", "default": true},
                        "texture": {"type": "string", "description": "forge.texture preset for the cloth (wool, linen, ...)."}
                    }, "required": ["kind"]}},
                    "detail": {"type": "string", "enum": ["low", "medium", "high"], "default": "medium", "description": "Sculpt resolution (8 / 5 / 3.5 mm)."},
                    "triangle_budget": {"type": "integer", "default": 24000},
                    "textures": {"type": "boolean", "default": true, "description": "Painterly textures on skin, hair and cloth."},
                    "eyes": {"type": "array", "items": {"type": "number"}, "description": "Iris colour, linear RGB (default warm dark brown)."},
                    "rest_pose": {"type": "string", "enum": ["idle", "a_pose"], "default": "idle", "description": "Pose the file shows with no Animator (trunk captures): the idle stance, or the A-pose the mesh is bound in."},
                    "face": face_schema(),
                    "portrait": {"type": "object", "description": "Hero face tier: a painted, frontal head (any project PNG or JPEG: a commission, a scan, any image model; eyes level) laid over the sculpted face, keeping the rig and blend shapes. Its own light is divided out; its drawing and some of its colour remain. eyes are the eye centres as image fractions (x right, y down), the viewer's left eye first; mouth is the centre of the lip line. Add any of the shape points (cheekbones, cheeks, jaw, chin, nose, mouth_corners, lips, eye_corners) and the sculpt's bone structure is fitted to the painting. Place every point with forge.portrait_check first.", "properties": portrait_properties(json!({
                        "strength": {"type": "number", "default": 0.85, "description": "How much of the painting's drawing comes through, 0..1."},
                        "color": {"type": "number", "default": 0.5, "description": "How much of its colour, 0..1."}
                    })), "required": ["image", "eyes", "mouth"]},
                    "motion": {"type": "object", "properties": {
                        "walk_speed": {"type": "number", "default": 1.25, "description": "m/s; stride and cadence follow."},
                        "run_speed": {"type": "number", "default": 3.2},
                        "arm_swing": {"type": "number", "default": 1.0},
                        "fps": {"type": "number", "default": 30},
                        "clips": {"type": "array", "items": {"type": "string", "enum": ["idle", "walk", "run", "turn_left", "turn_right", "point", "kneel", "raise_arms", "lie_down", "lying", "wake_up", "sit", "look_around", "talk"]}, "description": "Subset to generate (default all)."}
                    }},
                    "spawn": spawn_schema(),
                    "preview": preview_schema()
                },
                "required": ["name"]
            }),
        ),
        ToolDef::new(
            "forge.rig",
            "Turn a generated person (a GLB from forge.generate image_to_mesh, Meshy, TRELLIS.2 or any image-to-3D model; one figure \
standing with arms away from the body) into a game character -> assets/forge/<name>.glb: scaled to height and turned to the forge's \
conventions, decimated to triangle_budget, the standard 21-bone skeleton fitted to the body (arms measured and re-posed to the \
forge A-pose so every clip plays right), skinned, with all standard clips (idle, walk, run, kneel, ...), and the generator's \
painted-in light divided out of the texture so only the game's light falls on it. The roughness, metalness and normal maps come along. The result's extras \
report the measured arm angles and the light removed. Example: {\"name\":\"hero\",\"source\":\"assets/forge/hero_meshy.glb\",\"height\":1.82}",
            json!({
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Output name (assets/forge/<name>.glb)."},
                    "source": {"type": "string", "description": "Project path of the generated GLB."},
                    "height": {"type": "number", "default": 1.8, "description": "Standing height, meters."},
                    "sex": {"description": "0 male .. 1 female, or \"male\"/\"female\": skeleton proportions.", "type": ["number", "string"]},
                    "build": {"type": "number", "default": 0.5, "description": "0 slender .. 1 heavy (flesh radii for weighting)."},
                    "facing": {"type": "string", "enum": ["+z", "-z"], "default": "+z", "description": "Which way the source faces; generators write +Z (glTF front)."},
                    "triangle_budget": {"type": "integer", "default": 40000},
                    "delight": {"type": "number", "default": 1.0, "description": "How much of the generator's painted light to remove, 0..1."},
                    "texture_size": {"type": "integer", "default": 2048, "description": "Largest texture side in pixels."},
                    "maps": {"type": "boolean", "default": true, "description": "Keep the source's roughness, metalness and normal maps, so armour shines and fine relief shows."},
                    "face_morphs": {"type": "boolean", "default": true, "description": "Blend shapes for the face (blink, smile, speak); false makes a smaller file."},
                    "rest_pose": {"type": "string", "enum": ["idle", "a_pose"], "default": "idle"},
                    "motion": {"type": "object", "description": "Same as forge.humanoid motion (walk_speed, run_speed, arm_swing, fps, clips)."},
                    "spawn": spawn_schema(),
                    "preview": preview_schema()
                },
                "required": ["name", "source"]
            }),
        ),
        ToolDef::new(
            "forge.strands",
            "Grow hair or fur strand by strand from the surface of a model -> assets/forge/<name>.glb: thousands of thin tapered \
tubes in clumps, combed, hanging, curled, lying on what they grow from, skinned to the bones under them. For a person, make the \
figure with hair style none and grow it with scalp:true; for an animal, limit it with bone, within or part. spawn.worn_by puts it on \
a figure: it moves with the figure's bones (Worn) and its ends swing (BoneSprings). Numbers are metres. 5000 strands are \
180,000 triangles: for a hero, not a crowd. Example: {\"name\":\"hero_hair\",\"source\":\"assets/forge/hero.glb\",\"scalp\":true,\
\"length\":0.18,\"comb\":[0,0,0.4],\"spawn\":{\"name\":\"hero_hair\",\"worn_by\":\"hero\"}}",
            json!({
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Writes assets/forge/<name>.glb."},
                    "source": {"type": "string", "description": "Project path of the .glb it grows from."},
                    "scalp": {"type": "boolean", "default": false, "description": "Only where a person's hair grows, above the hairline of a figure with the forge's bones."},
                    "part": {"type": "string", "description": "Only from parts with this in their name."},
                    "bone": {"type": "string", "description": "Only where this bone carries the surface most."},
                    "within": {"type": "object", "description": "Only in this box, in the model's own space.", "properties": {"min": vec3(), "max": vec3()}, "required": ["min", "max"]},
                    "count": {"type": "integer", "default": 5000, "maximum": 60000},
                    "length": {"type": "number", "default": 0.12},
                    "uneven": {"type": "number", "default": 0.3, "description": "How much of its length a strand may lack, 0..1."},
                    "thickness": {"type": "number", "default": 0.0009, "description": "Real hair is 0.00008; thicker strands need fewer to cover."},
                    "segments": {"type": "integer", "default": 6, "description": "Joints along a strand; more for curls."},
                    "comb": {"type": "array", "items": {"type": "number"}, "description": "Which way it is combed, in the model's own space (-Z is ahead); longer is firmer: [0,0,0.4] is swept back."},
                    "lie": {"type": "number", "default": 0.6, "description": "How flat it leaves the surface: 0 straight up (a brush, a spiky head), 0.9 along it (sleek fur, long hair)."},
                    "gravity": {"type": "number", "default": 0.5, "description": "How much it hangs: 0 stands up, 1 falls."},
                    "clump": {"type": "number", "default": 0.6, "description": "How far strands draw together at their tips, 0..1."},
                    "clump_size": {"type": "integer", "default": 20, "description": "Strands in a clump."},
                    "curl": {"type": "number", "default": 0, "description": "Radius of its curls."},
                    "curl_length": {"type": "number", "default": 0.05, "description": "Length of hair in one turn of a curl."},
                    "frizz": {"type": "number", "default": 0.1, "description": "How unruly single strands are, 0..1."},
                    "color": {"type": "array", "items": {"type": "number"}, "description": "Linear RGB at the roots."},
                    "tip_color": {"type": "array", "items": {"type": "number"}, "description": "Linear RGB at the tips; default the same."},
                    "guides": {"type": "integer", "default": 12, "description": "Clumps with bones of their own, that swing and take the others along; 0: nothing swings."},
                    "stiffness": {"type": "number", "default": 2.5, "description": "How hard they spring back, in turns a second."},
                    "seed": {"type": "integer", "default": 1},
                    "spawn": {
                        "type": "object",
                        "description": "Optional: also place the result in the world.",
                        "properties": {
                            "name": {"type": "string", "description": "Entity name."},
                            "worn_by": {"type": "string", "description": "The figure it is put on, by name."},
                            "transform": {"type": "object", "description": "A Transform component. Leave it out for something worn."}
                        },
                        "required": ["name"]
                    },
                    "preview": preview_schema()
                },
                "required": ["name", "source"]
            }),
        ),
    ]
}

fn splat_tools() -> Vec<ToolDef> {
    vec![ToolDef::new(
        "forge.splat_from_mesh",
        "Bake a textured mesh (a generated prop, creature or figure GLB) into a Gaussian splat cloud -> assets/forge/<name>.ply, \
so it stands in a splat world drawn the way the world is: its painted colour shown as is (Splat true_color), soft-edged, no lit-mesh \
look against a painting. Splats are scattered over the surface by area, flat in it, coloured from the texture with the generator's \
painted light divided out; turned and scaled to the forge's conventions (Y up, faces -Z, base on y = 0). Static: use forge.rig \
for anything that must animate. Put the result in Splat {asset}. Example: {\"name\":\"lion_splat\",\"source\":\"assets/forge/lion.glb\",\"height\":1.1}",
        json!({
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "source": {"type": "string", "description": "Project path of the GLB."},
                "height": {"type": "number", "description": "Height in meters; omit to keep the source's size."},
                "facing": {"type": "string", "enum": ["+z", "-z"], "default": "+z"},
                "count": {"type": "integer", "default": 200000, "description": "Splats; 100k-300k for a prop."},
                "delight": {"type": "number", "default": 1.0},
                "size": {"type": "number", "default": 1.0, "description": "Splat size relative to their spacing."}
            },
            "required": ["name", "source"]
        }),
    )]
}

fn provider_tools() -> Vec<ToolDef> {
    vec![
        ToolDef::new(
            "forge.generate",
            "Generate an asset with an external AI provider and save it under assets/forge/: text_to_mesh / image_to_mesh \
(Meshy, Tripo, TRELLIS.2 -> <name>.glb; for a person, then forge.rig makes it a playable character), text_to_world (World Labs Marble, from a prompt or an image -> <name>.spz splats plus <name>_500k.spz, <name>_100k.spz, <name>_collider.glb, <name>_pano and <name>_meta.json with the scale needed to place them; options {model: \"marble-1.0-draft\"} is a cheap test; or provider \"world\", our own open-model worker, once platform_set_worker or VELAY_WORLD_URL has its address: the same files, already upright with the ground at y = 0, so place them with no rotation or scale; to walk in it, give an entity the _collider.glb as a MeshRenderer with visible false and a Collider of shape mesh_from_renderer), text_to_texture \
(Meshy -> <name>.png), text_to_image (our own open-model worker once platform_set_worker or VELAY_IMAGE_URL has its address, else Google Gemini -> <name>.png; options {aspect_ratio}, default 3:4, plus {seed, width, height} on the worker and {model} on Gemini; for a picture to turn into a mesh, ask for one whole object on a plain background), text_to_sfx / text_to_music / text_to_voice (ElevenLabs -> <name>.mp3). Keys come from MESHY_API_KEY, \
TRIPO_API_KEY, WORLDLABS_API_KEY, ELEVENLABS_API_KEY, GEMINI_API_KEY or ~/.velay/keys.json ({\"meshy\": \"...\"}); may cost provider credits. \
Mesh and world jobs take minutes, and a picture from our worker seconds once it is awake: this returns {job_id, status:\"pending\"}; poll forge.job_status. Poll our picture worker at least once a minute: it stops when nobody asks (the next request wakes it), and forgets what it had queued. Audio returns {status:\"done\", path}. \
Identical requests reuse the saved file. Prefer forge.model / forge.humanoid for things they can build (free, instant, rigged). \
Example: {\"name\":\"lion\",\"kind\":\"text_to_mesh\",\"prompt\":\"a maned lion lying down, painterly, warm umber\",\"spawn\":{\"name\":\"lion_1\"}}",
            json!({
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Output file base name."},
                    "kind": {"type": "string", "enum": ["text_to_mesh", "image_to_mesh", "text_to_world", "text_to_texture", "text_to_image", "text_to_sfx", "text_to_music", "text_to_voice"]},
                    "prompt": {"type": "string", "description": "What to make (or the line to speak for text_to_voice)."},
                    "image_url": {"type": "string", "description": "Public image URL for image_to_mesh (or an image prompt for text_to_world). image_path needs no hosting."},
                    "image_path": {"type": "string", "description": "Project path of a PNG, JPEG or WebP: the reference for image_to_mesh (Meshy) or text_to_world (Marble, world). Sent to the provider."},
                    "image_paths": {"type": "array", "items": {"type": "string"}, "description": "image_to_mesh (Meshy): up to 4 project paths showing one object from different angles, front first."},
                    "reference_images": {"type": "array", "items": {"type": "string"}, "description": "text_to_image: project paths of PNG/JPEG images the new one should resemble (a character's face, a style sheet, a sketch). Sent with the prompt."},
                    "provider": {"type": "string", "enum": ["meshy", "tripo", "marble", "elevenlabs", "google", "trellis", "world", "image"], "description": "Pick one; default is the first with a key. trellis: open-weights TRELLIS.2 image_to_mesh through a Velay GPU worker (workers/trellis), key = the worker's own. Its default demo backend takes your Hugging Face token instead and is for testing only: parts of it bar commercial use. world: text_to_world on our own GPU (workers/world), from a prompt, an image_path or both; options {seed, paths: 1..3 walks, eye_height, panorama: true when the image is a 2:1 panorama}. image: text_to_image on our own GPU (workers/image), up to 4 reference_images."},
                    "options": {"type": "object", "description": "Provider extras merged into the request, e.g. {\"art_style\":\"sculpture\"} (Meshy), {\"voice_id\":\"...\"} or {\"duration_seconds\":4} (ElevenLabs), {\"decimation_target\":20000} (trellis: the triangle count, 700000 without it; add \"fov\" when you know the camera: the degrees the object itself spans, 49 without it, and far too wide a guess grows stray lumps at the back)."},
                    "spawn": spawn_schema()
                },
                "required": ["name", "kind"]
            }),
        ),
        ToolDef::new(
            "forge.job_status",
            "Check a forge.generate job. Returns {status: pending|done|failed, progress 0..1}; when done, the saved paths \
(and the spawned entity if the request asked for one). With no job_id, lists all jobs. Example: {\"job_id\":\"meshy-1a2b3c4d-1\"}",
            json!({
                "type": "object",
                "properties": {"job_id": {"type": "string", "description": "From forge.generate."}}
            }),
        ),
    ]
}
