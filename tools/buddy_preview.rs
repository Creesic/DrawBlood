//! Offline inspection of recorded GPU displacements using Buddy's own mesh renderer.
#![allow(dead_code)]
include!(concat!(env!("BUDDY_RENDER"), "/common.rs"));
const W: usize = 1600;
const H: usize = 1000;
include!(concat!(env!("BUDDY_RENDER"), "/renderer.rs"));

fn transform(m: &[u8], p: V, w: f32) -> V {
    let row = |i:usize| read_v(&m[i*16..]).dot(p) + float(m,i*4+3)*w;
    V{x:row(0),y:row(1),z:row(2)}
}

fn main() {
    let args:Vec<_> = std::env::args().collect();
    let history = read(&args[1]);
    let mut output = std::io::BufWriter::new(fs::File::create(&args[2]).unwrap());
    let mut model = Model{tex:vec![],uv:read("uv.bin").chunks_exact(8)
        .map(|a|[float(a,0),float(a,1)]).collect(),faces:load_faces()};
    for (i,b) in read("textures.bin").chunks_exact(8).enumerate() {
        model.tex.push(Image{w:word(b,0),h:word(b,1),data:read(&format!("texture-{i}.rgba"))});
    }
    let mesh=read("vertices.bin");
    let clip=read("sit_and_stand.pose");
    let nodes=read("nodes.bin");
    let mut surface=vec![0u8;N*32];
    let mut pixels=vec![[0u8;3];W*H];
    let mut depth=vec![0f32;W*H];
    let mut center=None;
    let mut height=2.05f32;
    let frames=clip.len()/9568 - 1;
    assert_eq!(history.len(),600*3000*32);
    for t in (0..frames).step_by(2) {
        let pose=&clip[(t+1)*9568..];
        let state=&history[t*3000*32..];
        let delta=|i:usize|read_v(&state[32*i..]);
        let mut lo=V{x:1e6,y:1e6,z:0.};
        let mut hi=lo.scale(-1.);
        for (v,out) in mesh.chunks_exact(128).zip(surface.chunks_exact_mut(32)) {
            let mut p=V::default();
            let mut n=V::default();
            let bind=read_v(v).add(read_v(&v[112..]).scale(float(pose,2307)));
            for k in 0..4 {
                let m=&pose[48*word(v,12+k)..];
                let weight=float(v,16+k);
                p=p.add(transform(m,bind,1.).scale(weight));
                n=n.add(transform(m,read_v(&v[16..]),0.).scale(weight));
                p=p.add(delta(word(v,20+k)).scale(float(v,24+k)*float(v,3)));
            }
            lo.x=lo.x.min(p.x);lo.y=lo.y.min(p.y);
            hi.x=hi.x.max(p.x);hi.y=hi.y.max(p.y);
            let n=unit(n);
            for (a,b) in out.chunks_exact_mut(4).zip([p.x,p.y,p.z,0.,n.x,n.y,n.z,0.]) {
                a.copy_from_slice(&b.to_le_bytes());
            }
        }
        let aim=lo.add(hi).scale(0.5);
        let at=center.map_or(aim,|prev:V|prev.scale(0.83).add(aim.scale(0.17)));
        center=Some(at);
        let fit=(hi.x-at.x).max(at.x-lo.x)*2.55;
        let fit=fit.max((hi.y-at.y).max(at.y-lo.y)*2.19).max(1.65);
        height=fit.max(height*0.92+fit*0.08);
        for (y,row) in pixels.chunks_exact_mut(W).enumerate() {
            row[..800].fill(mix([199,219,226],[242,245,239],y as f32/H as f32));
            row[800..].fill(mix([14,24,42],[25,48,68],y as f32/H as f32));
        }
        depth.fill(-10.);
        model.raster(&mut pixels,&mut depth,&surface,(0,800,100,940),(0.,0.,at,height),false);
        let scale=840./height;
        for (i,node) in nodes.chunks_exact(32).enumerate() {
            let d=delta(i);
            let q=transform(&pose[48*word(node,3)..],read_v(node),1.).add(d).sub(at);
            let x=(1200.+scale*q.x) as i32;
            let y=(520.-scale*q.y) as i32;
            let col=mix([68,211,216],[255,144,56],len(d)/0.020);
            for dy in -4..=4 { for dx in -4..=4 {
                let r2=dy*dy+dx*dx;
                if r2>16 || x+dx<800 || x+dx>=1600 || y+dy<100 || y+dy>=940 { continue; }
                let idx=(y+dy) as usize*W+(x+dx) as usize;
                if q.z>depth[idx] {
                    depth[idx]=q.z;
                    pixels[idx]=mix(col,[16,31,54],r2 as f32*0.016);
                }
            }}
        }
        output.write_all(pixels.as_flattened()).unwrap();
    }
}
