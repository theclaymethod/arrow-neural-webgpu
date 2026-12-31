// Water from the lower wingtip. Adapted from Relate Studio's coast/spray.js.
// Sheets, beads and spume all start on the same two lips of the wake.
// Positions are closed-form in world time, including when seeking a paused take.
@group(1) @binding(0) var background: texture_2d<f32>;
@group(1) @binding(1) var wind: texture_3d<f32>;
@group(1) @binding(2) var wrap: sampler;
override COLS: u32 = 26u;
const UP = vec3f(0, 1, 0);
const GRAVITY = 9.8;
const FILM_DRAG = 0.16;
const QUAD = array<vec2f, 6>(vec2f(-1,-1), vec2f(1,-1), vec2f(-1,1), vec2f(-1,1), vec2f(1,-1), vec2f(1,1));

fn conditions(s: f32) -> vec2f {
  let f = clamp(s / U.viewport.w, 0.0, f32(PATH_N) - 1.01);
  let i = PATH_N * 2u + u32(f);
  let w = mix(pathData[i], pathData[i + 1u], fract(f));
  return vec2f(ss(0.30, 0.85, w.x), w.y);
}

fn jet(s: f32, side: f32) -> f32 {
  return clamp(0.64 + 0.66 * gn(vec2f(s * 1.15, side * 3.7), 801)
                    + 0.36 * gn(vec2f(s * 3.3, side * 7.1), 802), 0.14, 1.35);
}

fn burst(s: f32, side: f32) -> f32 {
  return clamp(0.5 + 0.75 * gn(vec2f(s * 0.42, side * 2.3), 831)
                   + 0.50 * gn(vec2f(s * 1.27, side * 4.1), 832)
                   + 0.34 * gn(vec2f(s * 3.90, side * 6.7), 833), 0.0, 1.5);
}

struct Launch {
  origin: vec3f,
  velocity: vec3f,
  tangent: vec3f,
  water: f32,
};

fn launch(s: f32, q: f32, side: f32, strength: f32) -> Launch {
  let f = clamp(s / U.viewport.w, 0.0, f32(PATH_N) - 1.01);
  let i = u32(f);
  let base = mix(pathData[i], pathData[i + 1u], fract(f)).xyz;
  let t = normalize(mix(pathData[PATH_N + i].xz, pathData[PATH_N + i + 1u].xz, fract(f)));
  let T = vec3f(t.x, 0, t.y);
  let across = cross(UP, T) * side;
  let g = gn(vec2f(s * 2.1, side * 5.3), 803);
  let fold = gn(vec2f(s * 9.0, q * 1.3 + side * 11.0), 804);
  let fine = gn(vec2f(s * 24.0, q * 0.8 + side * 13.0), 805);
  let speed = (0.7 + 5.7 * q * strength) * (1.0 + q*q * (0.30 * fold + 0.09 * fine));
  let angle = 0.24 + 0.80 * pow(q, 0.75) + 0.34 * g * q + 0.16 * fold;
  let origin = base + across * (0.07 + 0.05*q) + T * (0.20*q*strength) + UP * (0.008 + 0.22*q*strength);
  let v = speed * (across * cos(angle) + UP * sin(angle)) + T * (1.0 + 3.6*q*(0.7 + 0.5*g));
  return Launch(origin, v, T, base.y);
}

fn flight(v: vec3f, age: f32, drag: f32) -> vec3f {
  let dt = (1.0 - exp(-drag * age)) / drag;
  return v * dt - UP * GRAVITY * (age - dt) / drag;
}

fn velocity(v: vec3f, age: f32, drag: f32) -> vec3f {
  let decay = exp(-drag * age);
  return v * decay - UP * GRAVITY * (1.0 - decay) / drag;
}

fn tear(q: f32, strength: f32, seed: f32) -> f32 {
  return (0.022 + 0.135 * seed) * (1.45 - q) * (0.70 + 0.55 * strength);
}

fn lamp(p: vec3f) -> f32 {
  var l = 0.0;
  for (var i = 0; i < 6; i++) {
    l += U.segA[i].w * segO(p, U.segA[i].xyz, U.segB[i].xyz);
  }
  return min(l, 10.0) * U.misc.x;
}

struct Sheet {
  @builtin(position) pos: vec4f,
  @location(0) p: vec3f,
  @location(1) material: vec4f,
  @location(2) light: vec4f,
  @location(3) @interpolate(flat) side: f32,
};

@vertex
fn vs_sheet(@builtin(vertex_index) id: u32, @builtin(instance_index) face: u32) -> Sheet {
  let side = 2.0 * f32(face) - 1.0;
  let head = U.viewport.z - U.spray.z;
  let row = id / COLS;
  let s = select((floor(head / 0.02) - f32(row) + 1.0) * 0.02, head, row == 0u);
  let q = f32(id % COLS) / f32(COLS - 1u);
  let age = max(U.tip.w - passedAt(s + U.spray.z), 0.0);
  let w = conditions(s);
  // All vertices of a row share its speed and age. Collapse invisible
  // rows below the film, keeping the last visible triangles local.
  if (w.y >= 0.85 || age >= 0.55 || w.x == 0.0) {
    let base = frameAt(s);
    let p = base.P - UP * (ARROW_H * base.U.y - 0.05);
    return Sheet(U.viewProj * vec4f(p, 1), p, vec4f(s,q,age,0.0), vec4f(0), side);
  }
  let strength = jet(s, side);
  let j = launch(s, q, side, strength);
  let p = j.origin + flight(j.velocity, age, FILM_DRAG);
  let opacity = w.x * ss(0.85, 0.35, w.y) * ss(0.55, 0.38, age);
  return Sheet(U.viewProj * vec4f(p, 1), p, vec4f(s, q, age, strength),
               vec4f(lamp(p), p.y - j.water, w.y, opacity), side);
}

// Adjacent expanding holes leave a raised ligament on their bisector.
@fragment
fn fs_sheet(in: Sheet) -> @location(0) vec4f {
  let s = in.material.x;
  let q = in.material.y;
  let age = in.material.z;
  let strength = in.material.w;
  let stretch = strength * (0.30 + 5.7 * age);
  let uv = in.material.xy;
  let m = uv + vec2f(gn(uv * vec2f(13,7), 821), gn(uv * vec2f(9,11), 822)) * vec2f(0.035,0.045);
  let cell = vec2f(0.15, 0.17);
  let tile = vec2i(floor(m / cell));
  let seed = select(840, 830, in.side > 0);
  var nearest = 9.0;
  var second = 9.0;
  for (var y = -1; y <= 1; y++) {
    for (var x = -1; x <= 1; x++) {
      let b = tile + vec2i(x, y);
      let o = (vec2f(b) + 0.5 + (h2(vec3i(b, seed)) - 0.5) * 0.86) * cell;
      let t = tear(clamp(o.y, 0.0, 1.0), strength, h1(vec3i(b, seed + 3))) * (1.0 - 0.80 * in.light.z);
      let d = length((m - o) * vec2f(1, stretch)) - max((age - t) * 1.9, -0.06);
      second = min(second, max(nearest, d));
      nearest = min(nearest, d);
    }
  }
  let opened = max(-nearest, 0.0) / 1.9;
  let bead = gn(vec2f(m.x, q * stretch) * 31.0, 851) + 0.5 * gn(vec2f(m.x, q * stretch) * 67.0, 852);
  let width = (0.0058 + 0.0062 * h1(vec3i(tile, seed + 5))) * (1.0 + min(opened * 17.0, 1.9) * bead) * ss(0.24, 0.09, opened);
  let lip = (1.0-q)*stretch - 0.45*age + 0.045*gn(vec2f(s*13.0, in.side),853) + 0.02*gn(vec2f(s*31.0, in.side),854);
  let edge = min(max(nearest, width - (second-nearest)*0.5), lip);
  let grad = vec2f(dpdx(edge), dpdy(edge));
  let px = max(length(grad), 0.00001);
  let normal = normalize(cross(dpdx(in.p), dpdy(in.p)));
  let coc = clamp(abs(in.pos.w - 1.0/U.lens.x) * 0.045 - 0.0006, 0.0, 0.012) * U.viewport.y;
  let aa = px * (0.75 + 0.5*coc);
  // Below pixel scale integrate the remaining filaments instead of
  // tracing their outlines as one continuous bright line.
  let fine = mix(0.26 * ss(0.24,0.05,opened),1.0,ss(-aa,aa,nearest)) * ss(-aa,aa,lip);
  let coverage = mix(ss(-aa,aa,edge),fine,ss(0.0035,0.012,aa));
  let alpha = coverage * in.light.w * ss(-0.004, 0.012, in.light.y)
            * ss(0.45, 1.7, 1.0 / in.pos.w) * ss(0.25,0.13,opened);
  if (alpha < 0.01) { discard; }

  let V = normalize(U.camPos.xyz - in.p);
  let X = normalize(cross(UP, V));
  let rim = pow(1.0 - clamp(edge / 0.013, 0.0, 1.0), 1.5);
  let ripple = vec2f(gn(vec2f(s*19.0, q*stretch*9.0 + in.side),861), gn(vec2f(s*15.0, q*stretch*17.0),863));
  let bend = -grad / px * rim * 1.6 + ripple * 0.44;
  let N = normalize(normal * sign(dot(normal,V)) + X * bend.x - cross(V,X) * bend.y);
  let R = reflect(-V, N);
  let fresnel = 0.04 + 0.91 * pow(1.0 - abs(dot(N,V)), 5.0);
  let sky = skyClear(normalize(vec3f(R.x,abs(R.y)+0.015,R.z)));
  let reflected = sky * ss(-0.23, 0.05, R.y);
  let flash = pow(max(dot(R,normalize(U.body.xyz-in.p)), 0.0), 42.0);
  let milk = IRR_UP * 0.75 + LAMP * in.light.x * 0.07;
  var bg = milk * 0.40;
  if (U.spray.y == 0.0) {
    let offset = bend * (0.022 + 0.055 * rim) * min(7.0 * in.pos.w, 3.0);
    bg = textureSampleLevel(background, samp, (in.pos.xy - offset * U.viewport.y) / U.viewport.xy, 0).rgb;
  }
  let bubbles = 0.06 + 0.20 * ss(-0.05, 0.9, gn(vec2f(s*51.0,q*2.6),871)) + 0.30 * rim;
  let glass = mix(bg * (0.91 - 0.3*rim), milk, bubbles);
  let color = mix(glass, reflected, fresnel) + LAMP * in.light.x * (0.35*flash + 0.026*rim)
            + KEYC * pow(max(dot(R,KEY), 0.0), 90.0);
  let a = alpha * mix(0.98, 0.68, U.spray.y);
  return vec4f(color * a, a);
}

struct Bead {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
  @location(1) @interpolate(flat) color: vec4f,
  @location(2) @interpolate(flat) shape: vec3f,
  @location(3) @interpolate(flat) axis: vec2f,
};

fn hidden() -> Bead {
  var out: Bead;
  out.pos = vec4f(2, 2, 2, 1);
  return out;
}

fn rand(id: u32, k: i32) -> f32 {
  return h1(vec3i(i32(id), k, 901));
}

fn advect(p: vec3f, age: f32, T: vec3f, fast: f32) -> vec3f {
  let u = p * 0.21 + vec3f(0.05,-0.07,0.03)*age;
  let gust = textureSampleLevel(wind,wrap,u,0).xyz;
  let eddy = textureSampleLevel(wind,wrap,u*2.6+0.31,0).xyz;
  return T * mix(1.0, 4.2, fast) * (1.0 - exp(-age*2.6)) + vec3f(-0.9,0.10,-0.25)*age
       + gust * (1.0 - exp(-age*1.1)) * 0.40 + eddy * 0.24 * (1.0 - exp(-age*2.4));
}

fn backlight(p: vec3f, cloud: bool) -> vec3f {
  let ray = normalize(p - U.camPos.xyz);
  let trail = (U.segA[3].xyz + U.segB[3].xyz)*0.5;
  let mu = max(dot(ray, normalize(trail-p)), max(dot(ray, normalize(U.tip.xyz-p)), dot(ray, normalize(U.body.xyz-p))));
  let sky = skyClear(normalize(vec3f(ray.x, 0.10, ray.z)));
  let key = max(dot(ray, KEY), 0.0);
  let l = lamp(p) * LAMP;
  let glint = pow(max(mu, 0.0), 4.0);
  if (cloud) { return IRR_UP * 0.58 + sky * 0.46 + KEYC * pow(key,5.0)*0.22 + l * (0.053+0.098*glint); }
  return sky * 0.62 + IRR_UP * 0.16 + KEYC * pow(key,10.0)*0.90 + l * (0.10 + 0.60*glint);
}

// Evaluate flight once per drop. The four billboard vertices in both
// cameras read this same world position, radius, velocity and coverage.
struct Drop {
  position: vec4f,
  motion: vec4f,
};
@group(0) @binding(15) var<storage, read_write> dropOut: array<Drop>;
@group(1) @binding(3) var<storage, read> drops: array<Drop>;

@compute @workgroup_size(128)
fn cs_spray(@builtin(global_invocation_id) gid: vec3u) {
  let id = gid.x;
  if (id >= arrayLength(&dropOut)) { return; }
  dropOut[id].position.w = 0.0;
  // Six beads share the parent ligament. Wrap only behind the visible wake.
  let family = id / 6u;
  let j = f32(id % 6u) - 2.5;
  let offset = 36.0 * rand(family, 1);
  let root = floor((U.viewport.z - U.spray.z - offset) / 36.0)*36.0 + offset;
  let side = select(-1.0, 1.0, rand(family, 2) >= 0.5);
  let fast = conditions(root).y;
  let dew = rand(family,20) < mix(0.22,0.82,fast);
  let lip = dew || rand(family,3) < mix(0.36,1.0,fast);
  if (!dew && rand(family,21) < fast * 0.80) { return; }
  let spread = select(0.012, select(0.10,0.35,dew),lip);
  let s = root + (rand(id,5)-0.5)*spread*2.0 + j*0.004*(rand(family,6)-0.5);
  let q0 = select(pow(rand(family,4),0.62)*0.97, 0.10+0.75*rand(family,4), lip);
  let q = clamp(q0 + j*select(0.017,0.05,lip)*(0.6+0.8*rand(id,7)), 0.02, 1.0);
  let age = U.tip.w - passedAt(s + U.spray.z);
  let wet = conditions(s).x * ss(36.0, 28.8, U.viewport.z - s);
  if (age < 0.004 || age > select(1.15,2.2,dew) || wet < 0.01) { return; }
  let strength = jet(root, side);
  let split = tear(q,strength,rand(family,8));
  var separation = select(split+0.022+0.035*rand(id,9), 0.004, lip);
  if (dew) { separation = mix(split*0.8+0.02,0.004,fast); }
  let dt = age - separation;
  if (dt < 0.0) { return; }

  let u = max(rand(id,10),0.0001);
  var radius = min(select(0.0015,0.0008,lip)*pow(u,select(-0.47,-0.36,lip)),mix(select(0.015,0.006,lip),0.0022,fast));
  var drag = clamp(0.00078/radius,0.09,3.2);
  let scatter = normalize(vec3f(rand(id,11),rand(id,12),rand(id,13))-0.499);
  let jet0 = launch(s,q,side,strength);
  let start = jet0.origin + flight(jet0.velocity,separation,FILM_DRAG);
  var v = velocity(jet0.velocity,separation,FILM_DRAG) + scatter * select(0.42,1.5,lip) * (0.35+rand(id,14));
  var density = 1.0;
  if (dew) {
    radius = mix(0.0006,0.0011,fast) + mix(0.0009,0.0022,fast)*pow(u,5.0);
    drag = mix(4.5,7.5,rand(id,15));
    let power = burst(root,side);
    v = v * (1.0 + 0.45*fast*power) + scatter * mix(1.2,4.2,fast)*rand(id,16);
    density = mix(1.3,9.0*power*power,fast) * ss(2.2,0.5,age) * ss(0.0,0.03,dt);
  }
  var p = start + flight(v,dt,drag);
  var speed = velocity(v,dt,drag);
  if (dew) {
    p = start + v * ((1.0-exp(-drag*dt))/drag) - UP * 0.22*dt;
    p += advect(p,dt,jet0.tangent,fast);
    p.y = max(p.y,jet0.water+0.01+0.05*rand(id,17));
    speed = vec3f(0);
  }
  if (p.y < jet0.water + radius*0.4) { return; }
  dropOut[id] = Drop(vec4f(p,radius),vec4f(speed,density*wet));
}

@vertex
fn vs_drop(@builtin(vertex_index) vertex: u32, @builtin(instance_index) id: u32) -> Bead {
  let drop = drops[id];
  let radius = drop.position.w;
  if (radius <= 0.0) { return hidden(); }
  let p = drop.position.xyz;
  let c = U.viewProj * vec4f(p,1);
  if (c.w < 0.12 || any(abs(c.xy) > vec2f(1.25*c.w))) { return hidden(); }
  let speed = drop.motion.xyz;
  let dew = all(speed == vec3f(0));

  // Project both shutter endpoints. Conserve opacity as each drop stretches.
  let res = U.viewport.xy;
  let prev = U.prevViewProj * vec4f(p - speed * U.spray.x,1);
  var d = vec2f(0);
  if (prev.w > 0.05 && U.spray.y == 0.0) {
    d = (c.xy/c.w - prev.xy/prev.w) * res * 0.15 * mix(0.20,1.0,ss(0.004,0.012,U.spray.x));
  }
  let len = min(length(d),res.y*0.22)*select(1.0,0.35,dew);
  let dir = select(vec2f(1,0),d/max(length(d),0.001),len>0.01);
  let rp = radius * res.y * 0.5 / (U.lens.y*c.w);
  let coc = clamp(abs(1.0/c.w - 1.0/U.lens.x)*0.045 - 0.0006,0.0,0.012)*res.y;
  let r = clamp(sqrt(rp*rp + 0.80*coc*coc),0.62,90.0);
  let alpha = min(1.0,1.9*drop.motion.w*sq(rp/r)/(1.0+len/(1.2*r)));
  if (alpha < 0.002) { return hidden(); }
  let extent = QUAD[vertex] * (vec2f(r+len*0.5,r)+0.6);
  let shift = dir*extent.x + vec2f(-dir.y,dir.x)*extent.y;
  let pos = c + vec4f(shift*2.0*c.w/res,0,0);
  return Bead(pos,extent/r,vec4f(backlight(p,false),alpha),vec3f(len*0.5/r,r,rp/r),dir);
}

@fragment
fn fs_drop(in: Bead) -> @location(0) vec4f {
  let stretch = in.shape.x;
  let r = in.shape.y;
  let q = vec2f(max(abs(in.uv.x)-stretch,0.0),in.uv.y);
  let b = length(mix(in.uv/vec2f(1.0+stretch,1.0),q,ss(1.2,3.5,stretch)));
  let fade = 1.0 - min(stretch,1.0)*ss(0.15,1.0,abs(in.uv.x)/(1.0+stretch));
  let a = in.color.a * ss(1.0+0.55/r,1.0-0.75/r,b) * fade;
  if (a < 0.003) { discard; }
  var color = in.color.rgb;
  // Only resolved drops have room for the inverted image and a dark rim.
  let lens = ss(0.90,2.25,r) * in.shape.z / (1.0+3.2*stretch);
  if (lens > 0.0 && U.spray.y == 0.0) {
    let xy = in.axis * in.uv.x + vec2f(-in.axis.y,in.axis.x)*in.uv.y;
    let radial = min(b,0.995);
    let bend = 2.0 * (asin(radial) - asin(radial / 1.333));
    let uv = in.pos.xy/U.viewport.xy - vec2f(xy.x,-xy.y)*sin(bend)*0.12;
    let refracted = textureSampleLevel(background,samp,uv,0).rgb;
    let fresnel = 0.02 + 0.98*pow(1.0-sqrt(1.0-radial*radial),5.0);
    let specular = pow(max(0.0, 1.0 - dot(xy-vec2f(-0.32,0.56),xy-vec2f(-0.32,0.56))), 16.0);
    let core = refracted * vec3f(0.74,0.83,0.88) * (1.0-0.5*ss(0.75,0.95,b));
    color = mix(color, mix(core,color*1.9,fresnel) + color*(0.12+1.8*specular),lens);
  }
  return vec4f(color*a,a);
}

@vertex
fn vs_spume(@builtin(vertex_index) vertex: u32, @builtin(instance_index) id: u32) -> Bead {
  let offset = 84.0 * (f32(id)+rand(id,1)) / U.spray.w;
  let s = floor((U.viewport.z - U.spray.z - offset)/84.0)*84.0 + offset;
  let age = U.tip.w - passedAt(s+U.spray.z);
  let w = conditions(s);
  let life = mix(1.1,2.6,w.y)*(0.6+0.7*rand(id,5));
  if (age <= 0.0 || age >= life || w.x < 0.01) { return hidden(); }
  let side = select(-1.0,1.0,rand(id,2)>0.5);
  let power = burst(s,side);
  let strength = jet(s,side);
  let q = 0.10+0.80*rand(id,3);
  let j = launch(s,q,side,strength);
  let v = j.velocity * mix(0.75,1.55*(0.45+0.75*power),w.y)*(0.6+0.7*rand(id,4));
  let k = 5.0+1.5*rand(id,9);
  var p = j.origin + v*((1.0-exp(-k*age))/k);
  p += advect(p,age,j.tangent,w.y) + j.tangent*(rand(id,10)-0.5)*0.5;
  let g = age*(0.8+0.4*rand(id,7));
  let radius = mix(0.07,0.10,w.y)+0.10*rand(id,6)*rand(id,11)
             + mix(0.40,0.52,w.y)*(1.0-exp(-g*1.7))*(0.5+0.9*rand(id,12))+0.24*g;
  p.y = max(p.y,j.water+radius*0.30);
  let c = U.viewProj * vec4f(p,1);
  if (c.w < 0.4) { return hidden(); }
  let r = min(radius*0.5/(U.lens.y*c.w),0.42);
  let density = mix(0.013+0.023*strength*q,0.017+0.21*power*power*(0.30+0.7*rand(id,13)),w.y);
  let alpha = density * pow(0.20/radius,1.15) * w.x * ss(0.0,mix(0.10,0.02,w.y),age)
            * pow(1.0-age/life,1.3) * ss(0.4,2.2,c.w);
  if (alpha < 0.0015) { return hidden(); }
  let shift = QUAD[vertex] * r * U.viewport.y/U.viewport.xy;
  return Bead(c+vec4f(shift*2.0*c.w,0,0),QUAD[vertex],vec4f(backlight(p,true),alpha),vec3f(rand(id,8),age,radius),vec2f(1,0));
}

@fragment
fn fs_spume(in: Bead) -> @location(0) vec4f {
  let k = 1.0 - dot(in.uv,in.uv);
  if (k <= 0.0) { discard; }
  let u = vec3f(in.uv*(0.10+in.shape.z*0.42),in.shape.x*9.0+in.shape.y*0.12);
  let n = 0.24*textureSampleLevel(wind,wrap,u,0).x + 0.13*textureSampleLevel(wind,wrap,u*2.7,0).z;
  let a = mix(1.0,0.42,U.spray.y) * min(0.90, in.color.a * pow(k,1.4) * ss(-0.07,0.18,n+0.13*k)*2.2);
  return vec4f(in.color.rgb*a,a);
}
