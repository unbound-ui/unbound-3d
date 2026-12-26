#version 450
layout(location = 0) in vec3 in_pos;
layout(location = 5) in vec4 in_inst_row0; // Binding 1 (GpuInstanceData 96B) first vec4
layout(location = 0) out vec4 out_color;
void main() {
    gl_Position = vec4(in_pos, 1.0);
    out_color = in_inst_row0;
}
