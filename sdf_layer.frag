#version 330 core

in vec2 vUv;
in vec4 vColor;
in vec3 vWorldNormal;

out vec4 FragColor;

// Bind with GL_CLAMP_TO_EDGE and GL_LINEAR (matches Blender EXTEND + Linear)
uniform sampler2D uSdfTex;
uniform vec4 uTintColor;          // Default: vec4(1.0)

uniform float uThreshold;         // Default: 0.5
uniform float uSoftness;          // Default: 0.015

uniform bool uUseAlphaChannel;    // false = grayscale .r PNG, true = glTF .a texture
uniform bool uUseScreenSpaceAA;   // true = fwidth() crisp zoom, false = fixed uSoftness
uniform bool uLinearMapRange;     // true = exact Blender MapRange, false = smoothstep
uniform bool uHardCutout;         // true = exact Blender GREATER_THAN

// Optional simple lighting (set uUseLighting = false for pure flat unlit)
uniform bool uUseLighting;        // Default: false
uniform vec3 uLightDir;           // Normalized world-space direction TO light, e.g. normalize(vec3(0.4, 0.5, 1.0))
uniform float uAmbient;           // Default: 0.35

void main() {
    vec4 tex = texture(uSdfTex, vUv);
    float dist = uUseAlphaChannel ? tex.a : tex.r;

    // Compute screen-space derivative unconditionally before any branch/discard
    float aaWidth = fwidth(dist) * 0.5;

    float alpha;
    if (uHardCutout) {
        if (dist <= uThreshold) {
            discard;
        }
        alpha = 1.0;
    } else {
        float halfW = uUseScreenSpaceAA ? max(aaWidth, 1e-5) : max(uSoftness, 1e-5);
        if (uLinearMapRange) {
            alpha = clamp((dist - (uThreshold - halfW)) / (2.0 * halfW), 0.0, 1.0);
        } else {
            alpha = smoothstep(uThreshold - halfW, uThreshold + halfW, dist);
        }
        if (alpha <= 0.001) {
            discard;
        }
    }

    vec3 baseColor = vColor.rgb * uTintColor.rgb;
    if (uUseLighting) {
        vec3 n = normalize(vWorldNormal);
        float ndl = abs(dot(n, normalize(uLightDir))); // Two-sided diffuse
        baseColor *= mix(uAmbient, 1.0, ndl);
    }

    FragColor = vec4(baseColor, alpha);
}