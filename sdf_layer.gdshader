shader_type spatial;
render_mode cull_disabled;

// Standalone grayscale SDF PNG -> use_alpha_channel = false
// Embedded glTF baseColorTexture (1,1,1,SDF) -> use_alpha_channel = true
uniform sampler2D sdf_tex : repeat_disable, filter_linear;

// Matches Blender's default white vertex-color pass-through; tint to recolor dynamically
uniform vec4 tint_color : source_color = vec4(1.0);

uniform float threshold : hint_range(0.05, 0.95) = 0.5;
uniform float softness : hint_range(0.0, 0.25) = 0.015;
uniform float roughness : hint_range(0.0, 1.0) = 0.85;

uniform bool use_alpha_channel = false;
uniform bool use_screen_space_aa = true;
uniform bool linear_map_range = false; // true = exact Blender MapRange, false = smoothstep
uniform bool hard_cutout = false;      // true = exact Blender GREATER_THAN

void fragment() {
	vec4 tex = texture(sdf_tex, UV);
	float dist = use_alpha_channel ? tex.a : tex.r;

	// Compute screen-space derivative unconditionally before any branch/discard
	float aa_width = fwidth(dist) * 0.5;

	float alpha;
	if (hard_cutout) {
		if (dist <= threshold) {
			discard;
		}
		alpha = 1.0;
	} else {
		float half_w = use_screen_space_aa ? max(aa_width, 1e-5) : max(softness, 1e-5);
		if (linear_map_range) {
			alpha = clamp((dist - (threshold - half_w)) / (2.0 * half_w), 0.0, 1.0);
		} else {
			alpha = smoothstep(threshold - half_w, threshold + half_w, dist);
		}
		// Keeps empty pixels from writing depth over stacked layers behind them
		if (alpha <= 0.001) {
			discard;
		}
	}

	ALBEDO = COLOR.rgb * tint_color.rgb;
	ROUGHNESS = roughness;
	ALPHA = alpha;
	//Alpha Clipping :
	//ALPHA = dist;
	//ALPHA_SCISSOR_THRESHOLD = threshold;


}