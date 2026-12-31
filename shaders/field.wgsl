// NeuralParticleField. Bind field.bin verbatim. Change the binding to suit the host.
struct NeuralParticleField {
    scale: vec4f,
    bias: vec4f,
    input: array<vec4u, 16>,
    hidden: array<vec4u, 2>,
    output: array<vec4u, 2>,
    vortex: vec4u,
}
@group(2) @binding(0) var<uniform> field: NeuralParticleField;

fn i8x4(p: u32) -> vec4f { return vec4f(unpack4xI8(p)); }

// Camera is on +Z. Position in local cloud radii. Direction points toward the sun.
fn eval_neural_particle_light(pos: vec3f, density: f32, light_dir: vec3f) -> f32 {
    let p = pos * inverseSqrt(max(1., dot(pos,pos)));
    let sun = normalize(light_dir);
    let d = clamp(density, .25, 6.) / 6.;
    let r2 = dot(p,p);
    let mu = dot(p,sun);
    let a = vec4f(r2, mu, d, mu*d);
    let b = vec4f(p.z, sun.z, r2*r2, mu*mu);
    var result = field.bias.x;
    for (var i=0u; i<8u; i++) {
        let l = field.input[2*i];
        let h = field.input[2*i+1];
        let pre = vec4f(dot(i8x4(l.x),a)+dot(i8x4(l.y),b),
                        dot(i8x4(l.z),a)+dot(i8x4(l.w),b),
                        dot(i8x4(h.x),a)+dot(i8x4(h.y),b),
                        dot(i8x4(h.z),a)+dot(i8x4(h.w),b));
        let v = max(vec4f(0.), pre*field.scale.x + i8x4(field.hidden[i/4][i%4])*field.scale.y);
        result += dot(v, i8x4(field.output[i/4][i%4]))*field.scale.z;
    }
    return clamp(result, 0., 2.);
}

fn arrow_particle_light(world: vec3f, center: vec3f, radius: f32, density: f32,
                        eye: vec3f, sun: vec3f) -> f32 {
    let z = normalize(eye-center);
    let up = select(vec3f(0.,1.,0.),vec3f(1.,0.,0.),abs(z.y)>.98);
    let x = normalize(cross(up,z));
    let to_local = transpose(mat3x3f(x,cross(z,x),z));
    return eval_neural_particle_light(to_local*(world-center)/max(.0001,radius),
                                      density,to_local*sun);
}
