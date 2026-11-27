use super::{resize_plane, DenseKv, Result, HD, HEAD_ROWS, MIN_CAP};
use rocmrc::hiprtc::compile_hsaco;
use rocmrc::{HipContext, HipFunction, HipSlice, HipStream, LaunchConfig, PushKernelArg};
use std::sync::Arc;

const WIDTH: usize = 16;
const COMMITTED: usize = 592;
const CAP: usize = 640;
const VISITS: [usize; 2] = [40, 8];
const HEADS: [usize; 2] = [VISITS[0] * HEAD_ROWS, VISITS[1] * HEAD_ROWS];

fn produce(
    stream: &HipStream,
    fill: &HipFunction,
    buffer: &mut HipSlice<u16>,
    plane: usize,
    cap: usize,
    start: usize,
) -> Result<()> {
    let (plane_id, cap, start, rows) = (plane as u32, cap as u32, start as u32, WIDTH as u32);
    let mut launch = stream.launch_builder(fill);
    launch
        .arg(buffer)
        .arg(&plane_id)
        .arg(&cap)
        .arg(&start)
        .arg(&rows);
    // The grid covers precisely the committed chunk and allocated stripe count.
    unsafe {
        launch.launch(LaunchConfig {
            grid_dim: ((rows * HD as u32).div_ceil(256), HEADS[plane] as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        })?;
    }
    Ok(())
}

fn replay(
    stream: &Arc<HipStream>,
    fill: &HipFunction,
    elastic: bool,
) -> Result<([Vec<u16>; 2], Vec<usize>)> {
    let initial = if elastic { MIN_CAP } else { CAP };
    let mut planes = [
        DenseKv::allocate(stream, HEADS[0] * initial * HD)?.ok_or("initial SWA plane")?,
        DenseKv::allocate(stream, HEADS[1] * initial * HD)?.ok_or("initial full plane")?,
    ];
    let mut cap = initial;
    let mut capacities = vec![initial];
    for start in (0..COMMITTED).step_by(WIDTH) {
        if start + WIDTH > cap {
            let next = cap + MIN_CAP;
            let (true, Some(swa)) = resize_plane(stream, &planes[0], cap, next, VISITS[0], HD)?
            else {
                return Err("SWA plane could not grow".into());
            };
            let (true, Some(full)) = resize_plane(stream, &planes[1], cap, next, VISITS[1], HD)?
            else {
                return Err("full plane could not grow".into());
            };
            stream.synchronize()?;
            planes = [swa, full];
            cap = next;
            capacities.push(cap);
        }
        for (plane, owner) in planes.iter_mut().enumerate() {
            produce(stream, fill, owner.buffer_mut(), plane, cap, start)?;
        }
    }
    assert_eq!(cap, CAP);
    let swa = stream.clone_dtoh(planes[0].buffer())?;
    let full = stream.clone_dtoh(planes[1].buffer())?;
    stream.synchronize()?;
    Ok(([swa, full], capacities))
}

fn compare(plane: usize, grown: &[u16], direct: &[u16]) {
    assert_eq!(grown.len(), HEADS[plane] * CAP * HD);
    assert_eq!(direct.len(), grown.len());
    for (index, (&grown, &direct)) in grown.iter().zip(direct).enumerate() {
        let (head, row, channel) = (index / (CAP * HD), index / HD % CAP, index % HD);
        let expected = if row < COMMITTED {
            (1 + (4099 * plane + 769 * head + 131 * row + 193 * channel) % 65535) as u16
        } else {
            0
        };
        assert!(grown == expected && direct == expected,
            "plane {plane}, head {head}, row {row}, channel {channel}: expected {expected}, grown {grown}, direct {direct}");
    }
}

#[test]
#[ignore = "requires named exclusive gfx1201 handoff; no model is loaded"]
fn synthetic_live_growth() -> Result<()> {
    let ctx = HipContext::new(0)?;
    let props = ctx.properties()?;
    assert_eq!(ctx.gfx_arch()?.split(':').next(), Some("gfx1201"));
    assert_eq!(
        (
            props.warpSize,
            props.pciDomainID,
            props.pciBusID,
            props.pciDeviceID
        ),
        (32, 0, 3, 0)
    );
    let stream = ctx.new_stream()?;
    let source = r#"extern "C" __global__ void k_growth_pattern(unsigned short *dst, unsigned plane, unsigned cap,
                                              unsigned start, unsigned rows) {
    const unsigned cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= rows * 128) return;
    const unsigned head = blockIdx.y;
    const unsigned row = start + cell / 128;
    const unsigned channel = cell % 128;
    const unsigned pattern = 1 + (plane * 4099 + head * 769 + row * 131 + channel * 193) % 65535;
    dst[(head * cap + row) * 128 + channel] = static_cast<unsigned short>(pattern);
}"#;
    let module = ctx.load_module(compile_hsaco(source, ctx.gfx_version()?)?)?;
    let fill = module.load_function("k_growth_pattern")?;
    let (grown, growth) = replay(&stream, &fill, true)?;
    let (direct, fixed) = replay(&stream, &fill, false)?;
    assert_eq!(growth, [64, 128, 192, 256, 320, 384, 448, 512, 576, 640]);
    assert_eq!(fixed, [640]);
    for plane in 0..2 {
        compare(plane, &grown[plane], &direct[plane]);
    }
    println!(
        "dense KV growth exact: {} live and {} unwritten u16 words per arm",
        HEADS.iter().sum::<usize>() * COMMITTED * HD,
        HEADS.iter().sum::<usize>() * (CAP - COMMITTED) * HD
    );
    Ok(())
}
