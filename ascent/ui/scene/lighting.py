"""The sunlit shader (moved unchanged from the old scene3d.py), plus sharing and updating helpers."""
from pyqtgraph.opengl import shaders


def make_sunlit_shader(specular_strength=0.4, shininess=48.0, ambient_strength=0.48):
    """Directional sunlight with diffuse, ambient and Blinn-Phong specular."""

    return shaders.ShaderProgram(
        "sunlit_rocket",
        [
            shaders.VertexShader("""
                uniform mat4 u_mvp;
                uniform mat3 u_normal;

                attribute vec4 a_position;
                attribute vec3 a_normal;
                attribute vec4 a_color;

                varying vec4 v_color;
                varying vec3 v_normal;

                void main() {
                    v_normal = normalize(u_normal * a_normal);
                    v_color = a_color;
                    gl_Position = u_mvp * a_position;
                }
            """),

            shaders.FragmentShader("""
                #ifdef GL_ES
                precision mediump float;
                #endif

                uniform float u_light_x;
                uniform float u_light_y;
                uniform float u_light_z;

                uniform float u_specular_strength;
                uniform float u_shininess;
                uniform float u_ambient_strength;

                varying vec4 v_color;
                varying vec3 v_normal;

                void main() {
                    vec3 N = normalize(v_normal);

                    // Direction from the surface towards the sun.
                    vec3 L = normalize(vec3(
                        u_light_x,
                        u_light_y,
                        u_light_z
                    ));

                    // Approximate viewing direction in camera coordinates.
                    vec3 V = vec3(0.0, 0.0, 1.0);

                    // Diffuse illumination.
                    float diffuse = max(dot(N, L), 0.0);

                    // Blinn-Phong specular reflection.
                    vec3 H = normalize(L + V);
                    float specular = 0.0;

                    if (diffuse > 0.0) {
                        specular = pow(
                            max(dot(N, H), 0.0),
                            u_shininess
                        );
                    }

                    // Ambient + directional sunlight.
                    // General atmospheric illumination
                    vec3 ambient = v_color.rgb * u_ambient_strength;

                    // Additional blue illumination from the sky.
                    // Upward-facing surfaces receive more of this contribution.
                    float sky_factor = max(N.z, 0.0);
                    vec3 sky_light = vec3(0.18, 0.24, 0.34)
                                    * sky_factor * 0.30;

                    // Direct sunlight
                    vec3 direct = v_color.rgb * diffuse * 0.58;

                    // Warm specular reflection
                    vec3 highlight = vec3(1.0, 0.88, 0.72)
                                    * specular * u_specular_strength;

                    // Combine illumination
                    vec3 final_color = ambient + sky_light
                                    + direct + highlight;

                    gl_FragColor = vec4(final_color, v_color.a);
                }
            """)
        ],
        uniforms={
            "u_light_x": [0.0],
            "u_light_y": [0.0],
            "u_light_z": [1.0],
            "u_specular_strength": [float(specular_strength)],
            "u_shininess": [float(shininess)],
            "u_ambient_strength": [float(ambient_strength)],
        }
    )


def shader_for(specular, shininess, ambient=0.48):
    """A fresh shader for every mesh, as in the original working code."""
    return make_sunlit_shader(round(float(specular), 3), round(float(shininess), 1),
                              round(float(ambient), 3))


def set_light_uniforms(items, lx, ly, lz):
    """Push the sun direction (camera space) into the shader of each mesh item."""
    for item in items:
        shader = item.shader()
        shader.setUniformData("u_light_x", [lx])
        shader.setUniformData("u_light_y", [ly])
        shader.setUniformData("u_light_z", [lz])
