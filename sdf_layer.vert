#version 330 core

layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec2 aUv;
layout(location = 3) in vec4 aColor; // If your mesh stores RGB only, change to vec3 and pass vec4(aColor, 1.0)

uniform mat4 uModel;
uniform mat4 uView;
uniform mat4 uProj;

out vec2 vUv;
out vec4 vColor;
out vec3 vWorldNormal;

void main() {
    vUv = aUv;
    vColor = aColor;
    vWorldNormal = mat3(transpose(inverse(uModel))) * aNormal;
    gl_Position = uProj * uView * uModel * vec4(aPos, 1.0);
}