#!/usr/bin/env python3
"""cleanmatte: cut the person out of a clip with a clean, steady edge. The one cut-out tool for the video skills.

  cleanmatte.py IN.mp4 OUT.mp4 [--size WxH] [--from S --dur D] [--fg FG.mp4] [--sheet S.jpg]

OUT.mp4   the matte: white = the person, black = the room, one frame for every frame of IN, at the clip's own frame rate.
--size    size of the matte (default: the clip, at most 2304 on its long side)
--fg      the same clip at its own full size, untouched except for the person's edge pixels: they take the colour from just inside, so no rim of the
          wall shows on a new background. Merge OUT with FG instead of with IN, and add no blur or contrast to the matte: it is finished.
--sheet   a contact sheet on magenta: look at it

Apple Vision gives a soft mask that wobbles and guesses. What makes it clean is what happens after:
  1. Vision looks at every frame at two sizes. Where the two disagree it is guessing: inside the outline that is the person, anywhere else the mask keeps what it had
  2. the camera stands still, so the empty room is learned from the clip itself. What looks exactly like the empty room is not the person (the mic, a lit
     patch of wall). A half-seen blur that does not look like the room is the person (a sleeve in motion). A moving camera gives no room, and this step sits out
  3. loose bits and thin strips go, small holes are filled
  4. a guided filter lines the edge up with the real edge in the picture (cap, hair, fingers), and the edge comes in by a hair
  5. where the picture did not change the edge holds still; where the person moves it follows at once, and it starts again on every jump cut
Steps 1 to 3 are decided at 960 px, only the edge is worked out at full size. Needs macOS, swiftc, ffmpeg, Python with numpy and OpenCV.
"""
import argparse, hashlib, os, subprocess as sp, sys, threading
import cv2, numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
BT = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]
G = lambda x, s: cv2.GaussianBlur(x, (0, 0), s)
clip = lambda x, lo, span: np.clip((x - lo) / span, 0, 1)
disc = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))
root = lambda x: np.sqrt(np.maximum(x, 0) * 255)      # compare the shadows as closely as the lights. Measured in a dark room: the room is 1-3 off itself, the person 12 or more off it


def vision():
    src = f"{HERE}/cleanmatte.swift"; h = hashlib.md5(open(src, "rb").read()).hexdigest()[:8]; exe = os.path.expanduser(f"~/.cache/reels-edit/bin/cleanmatte-{h}")
    if not os.path.exists(exe):
        os.makedirs(os.path.dirname(exe), exist_ok=True); t = f"{exe}.{os.getpid()}"; sp.run(["swiftc", "-O", src, "-o", t], check=True, stderr=sp.DEVNULL); os.replace(t, exe)
    return exe


def probe(f):
    w, h, r = sp.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,r_frame_rate:stream_side_data=", "-of", "csv=p=0", f], capture_output=True, text=True, check=True).stdout.split("\n")[0].split(",")[:3]
    return int(w), int(h), r


class Look:
    """Apple Vision at one size: put() a frame in, get() its mask."""
    def __init__(s, z): s.z = z; s.p = sp.Popen([vision(), str(z[0]), str(z[1])], stdin=sp.PIPE, stdout=sp.PIPE, bufsize=1 << 22)
    def put(s, rgb): s.p.stdin.write(cv2.cvtColor(cv2.resize(rgb, s.z, interpolation=cv2.INTER_AREA) if rgb.shape[1] != s.z[0] else rgb, cv2.COLOR_RGB2BGRA).tobytes()); s.p.stdin.flush()
    def get(s): b = s.p.stdout.read(s.z[0] * s.z[1]); return np.frombuffer(b, np.uint8).reshape(s.z[1], s.z[0]) if len(b) == s.z[0] * s.z[1] else None
    def end(s): s.p.stdin.close()


def frames(src, cut, w, h, vf="", n=None):
    d = sp.Popen(["ffmpeg", "-v", "error", *cut, "-i", src, "-map", "0:v:0", "-vf", f"{vf}scale={w}:{h}:flags=area:in_color_matrix=bt709", "-fps_mode", "passthrough", *(["-frames:v", str(n)] if n else []), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=sp.PIPE, bufsize=1 << 22)
    while True:
        b = d.stdout.read(w * h * 3)
        if len(b) < w * h * 3: break
        yield np.frombuffer(b, np.uint8).reshape(h, w, 3)
    d.stdout.close(); d.wait()


def guided(I, q, r, eps):
    """q lined up with the edges of I, and how much edge there was to line up with (0 to 1)."""
    b = lambda z: cv2.boxFilter(z, -1, (2 * r + 1,) * 2); mI, mq = b(I), b(q); v = np.maximum(b(I * I) - mI * mI, 0)
    a = (b(I * q) - mI * mq) / (v + eps); return b(a) * I + b(mq - a * mI), clip(b(v / (v + eps)) * 1.6, .1, 1)


def learn_room(src, cut, z, total):
    """The empty room at z size, from up to 120 frames: its colour, and where it is known (seen empty in enough frames, and always the same)."""
    k = max(1, total // 120); eye = Look(z); C = []
    for f in frames(src, cut, *z, vf=f"select='not(mod(n,{k}))',", n=130): C.append(f)
    def feed():
        for f in C: eye.put(f)
        eye.end()
    threading.Thread(target=feed, daemon=True).start(); A = [cv2.dilate(eye.get(), np.ones((7, 7), np.uint8)) < 20 for _ in C]
    if len(C) < 12: return None
    C, A = np.stack(C), np.stack(A); cnt = A.sum(0); room = np.zeros((z[1], z[0], 3), np.float32); wob = np.zeros((z[1], z[0]), np.float32)
    for y in range(0, z[1], 30):                                                                       # the middle value of the frames with nobody there; in strips, to stay small in memory
        no = ~A[:, y:y + 30, :, None]; at = (np.maximum(cnt[y:y + 30], 1) - 1)[None, ..., None] // 2; mid = lambda c: np.take_along_axis(np.sort(np.where(no, np.int16(999), c), 0), at, 0)[0]
        c = C[:, y:y + 30].astype(np.int16); md = mid(c); room[y:y + 30] = md; wob[y:y + 30] = mid(np.abs(c - md)).max(-1)
    seen = cnt >= max(6, .08 * len(C)); known = (seen & (wob < 4)).astype(np.float32)
    if (wob[seen] < 4).mean() < .9: return False                                                          # the camera moved (a tripod scores .99, handheld about .3): no room to learn
    return (root(G(room, 1)), G(known, 1.5) * known) if known.mean() > .25 else None                     # the person fills the frame: too little room to be of use


class Decide:
    """Who is the person, at 960 px. Takes both masks and the picture, gives the mask back with the guesses settled."""
    def __init__(s, room, moving=False): s.room = room; s.moving = moving; s.prev = s.lum = s.age = None; s.jumps = s.away = 0

    def __call__(s, a1, a2, rgb):
        sq = root(G(rgb.astype(np.float32), 1)); lum = sq.max(-1); still = None
        if s.lum is not None:
            d = np.abs(lum - s.lum); him = s.prev > .5; s.moved = float((d[him] > 14).mean()) if him.any() else 0
            if s.moved > .3: s.jumps += 1                                                                 # a jump cut: start again
            else: d = G(d, 1.6); still = np.exp(-np.maximum(d - min(1.5 * np.median(d), 3), 0) / 4) * (not s.moving or .5)      # less than the camera's own noise is still; on a moving camera a plain wall only looks still
        lo, hi = np.minimum(a1, a2), np.maximum(a1, a2); a = a1; doubt = clip(G(hi - lo, 1.3), .22, .2)
        if doubt.max() > .05:
            pad = cv2.copyMakeBorder((lo > .8).astype(np.uint8), 20, 20, 20, 20, cv2.BORDER_REPLICATE); inside = cv2.morphologyEx(pad, cv2.MORPH_CLOSE, disc(31))[20:-20, 20:-20].astype(np.float32)
            a = a * (1 - doubt) + doubt * np.maximum(lo if still is None else still * s.prev + (1 - still) * (a1 + a2) / 2, inside)
        ok = False
        if s.room is not None:
            room, known = s.room; d = G(np.abs(sq - room).max(-1), 1.6); free = (known > .5) & (hi < .05)
            ok = free.sum() > .03 * free.size and float(np.median(d[free])) < 5; s.away += not ok              # another framing or another place: that room says nothing here
        if ok:
            lo = G(lo, 2); same, other = G(clip(6 - d, 0, 2.5) * known, .8), clip(d, 9, 5) * known
            a = a * (1 - same * clip(.997 - lo, 0, .02))                                                  # only what Vision is fully sure of may look like the room
            s.age = np.where(hi > .5, 0, 9 if still is None else np.minimum(s.age + 1, 9)).astype(np.float32)
            blink = cv2.morphologyEx(((s.age > 0) & (s.age < 4) & ((d > 11) | (known < .5))).astype(np.uint8), cv2.MORPH_OPEN, disc(15))      # the person was there up to three frames ago, it is not the room yet, and it is a whole area: Vision blinked
            a = np.maximum(a + (1 - a) * other * clip(hi, .4, .25), blink)
            sv = (a > .5).astype(np.uint8); thin = cv2.dilate(sv - cv2.morphologyEx(cv2.copyMakeBorder(sv, 9, 9, 9, 9, cv2.BORDER_REPLICATE), cv2.MORPH_OPEN, disc(13))[9:-9, 9:-9], np.ones((3, 3), np.uint8))
            a = a * (1 - thin * (1 - other) * clip(.99 - lo, 0, .03))                                       # a thin strip Vision is not sure of and the room cannot vouch for (the rim of the mic)
            a = clip(a, .28, .4)                                                                          # the room had its say: what is left half-seen is the person (a dark sleeve on a dark chair)
        k, lab, st, _ = cv2.connectedComponentsWithStats((a > .4).astype(np.uint8), connectivity=8)
        if k > 1:
            big = st[1:, 4].max(); ok = np.zeros(k, np.uint8)
            for j in range(1, k):
                if st[j, 4] == big: ok[j] = 1
                elif st[j, 4] > max(.02 * big, 160): m = (lab == j).astype(np.uint8); ok[j] = cv2.mean(a, m)[0] > .85 and cv2.mean(np.minimum(a1, a2), m)[0] > .85       # a hand clear of the body, not a patch of wall
            keep = ok[lab]; a = a * cv2.dilate(keep, np.ones((5, 5), np.uint8)); k, lab, st, _ = cv2.connectedComponentsWithStats(1 - keep, connectivity=4)
            fill = np.array([j > 0 and x > 0 and y > 0 and x + w < a.shape[1] and y + h < a.shape[0] and n < .012 * big and cv2.mean(hi, (lab == j).astype(np.uint8))[0] > .3 for j, (x, y, w, h, n) in enumerate(st)], np.uint8)
            if fill.any(): a = np.maximum(a, G(cv2.dilate(fill[lab], np.ones((5, 5), np.uint8)).astype(np.float32), .7))      # small holes, closed on all sides, where Vision saw something of the person (not the gap between an arm and the body)
        a = a * G(cv2.dilate((a > .8).astype(np.uint8), np.ones((13, 13), np.uint8)).astype(np.float32), 1)             # a half-seen thing far from the person is not the person
        s.prev, s.lum = a, lum; s.still = still; return a


def main():
    A = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); A.add_argument("src"); A.add_argument("out"); A.add_argument("--size"); A.add_argument("--from", dest="ss", type=float); A.add_argument("--dur", type=float)
    A.add_argument("--fg"); A.add_argument("--sheet"); A.add_argument("--smooth", help="ignored: the smoothing follows the picture"); A = A.parse_args()
    SW, SH, rate = probe(A.src); cut = (["-ss", f"{A.ss:.5f}"] if A.ss is not None else []) + (["-t", f"{A.dur:.5f}"] if A.dur is not None else [])
    dur = A.dur or float(sp.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", A.src], capture_output=True, text=True).stdout)
    fit = lambda n: tuple(round(x * min(1, n / max(SW, SH)) / 2) * 2 for x in (SW, SH)); OW, OH = map(int, A.size.split("x")) if A.size else fit(2304)
    W, H = fit(min(2304, max(1280, OW, OH))); V1, V2 = fit(min(1920, max(W, H))), fit(960); u = max(W, H) / 2304; up = lambda x: cv2.resize(x, (W, H), interpolation=cv2.INTER_CUBIC)
    room = learn_room(A.src, cut, V2, max(1, round(dur * eval(rate)))); moving = room is False; room = room or None; e1, e2 = Look(V1), Look(V2); Q = []; more = threading.Semaphore(0); free = threading.Semaphore(8)
    def feed():
        for f in frames(A.src, cut, W, H): free.acquire(); Q.append(f); e1.put(f); e2.put(f); more.release()
        Q.append(None); more.release(); e1.end(); e2.end()
    threading.Thread(target=feed, daemon=True).start()
    enc = lambda f, pf, crf: sp.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", pf, "-s", f"{W}x{H}", "-r", rate, "-i", "-", "-vf", f"scale={OW}:{OH}:flags=bicubic:out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), *BT, f], stdin=sp.PIPE)
    eo = enc(A.out, "gray", 8); ef = None
    if A.fg: ef = sp.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{W}x{H}", "-r", rate, "-i", "-", *cut, "-i", A.src, "-filter_complex",
                            f"[1:v:0]setpts=N/({rate})/TB[b];[0:v]setpts=N/({rate})/TB,scale={SW}:{SH}:flags=bicubic:out_color_matrix=bt709:out_range=tv,format=yuva420p[e];[b][e]overlay=format=yuv420:eof_action=pass,format=yuv420p[v]",
                            "-map", "[v]", "-r", rate, "-c:v", "libx264", "-preset", "veryfast", "-crf", "11", "-g", "15", *BT, A.fg], stdin=sp.PIPE)
    r = max(3, round(7 * u)); m = 24; prev = np.zeros((H, W), np.float32); chk = []; n = 0; decide = Decide(room, moving)
    while True:
        more.acquire(); p = Q.pop(0)
        if p is None: break
        b1, b2 = e1.get(), e2.get(); free.release()
        if b1 is None or b2 is None: break
        v1 = cv2.resize(b1, V2, interpolation=cv2.INTER_AREA).astype(np.float32) / 255; a = decide(v1, b2.astype(np.float32) / 255, cv2.resize(p, V2, interpolation=cv2.INTER_AREA))
        soft = clip(v1, .28, .4) if room is not None else v1; ch = G(cv2.dilate((np.abs(a - soft) > .25).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32), 1.5)      # where the decision went against Vision
        s = V2[0] / W; ys, xs = np.where((a > .02) | (cv2.resize(prev, V2, interpolation=cv2.INTER_AREA) > .02)); out = np.zeros((H, W), np.float32); box = None
        if len(xs):                                                                                       # the edge, at full size, only where the person is
            x0, x1, y0, y1 = max(0, int(xs.min() / s) - m), min(W, int(xs.max() / s) + m), max(0, int(ys.min() / s) - m), min(H, int(ys.max() / s) + m); box = slice(y0, y1), slice(x0, x1)
            full = up(b1).astype(np.float32)[box] / 255; full = clip(full, .28, .4) if room is not None else full; c = up(ch)[box]; q = np.clip(full * (1 - c) + up(G(a, 1))[box] * c, 0, 1)
            g = G(cv2.cvtColor(p[box], cv2.COLOR_RGB2GRAY), 1.1 * u).astype(np.float32) / 255; core = cv2.erode((q > .9).astype(np.uint8), np.ones((2 * r + 1,) * 2, np.uint8))      # deep inside nothing may turn see-through
            e, sure = guided(g, q, r, 1e-3); o = np.maximum(clip(e, .36, .46) * sure + clip(G(q, 2.6 * u), .42, .3) * (1 - sure), core)      # black clothes on a black chair: no edge to find, so the mask keeps its own, smoothed
            if decide.still is not None:
                pv = prev[box]; big = clip(G(np.abs(cv2.resize(o, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA) - cv2.resize(pv, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)), 2.4), .12, .25); big = cv2.resize(big, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)      # a whole area changed, not just the edge
                w = up(decide.still)[box] * (.45 * (1 - big) if room is not None or moving else .45 + .4 * big); o = o * (1 - w) + pv * w      # with a room to check against, or with the camera moving, that is the person; else it is Vision's doubt
            near = cv2.dilate((o > .75).astype(np.uint8), np.ones((2 * round(9 * u) + 1,) * 2, np.uint8)); out[box] = clip(o, .05, .93) * G(near.astype(np.float32), 1.5 * u)      # no faint crumbs off the edge
        prev = out; eo.stdin.write((out * 255 + .5).astype(np.uint8).tobytes())
        if A.fg or A.sheet:
            c = p.copy(); rim = np.zeros((H, W, 1), np.uint8)
            if box:
                o, pb = out[box], p[box].astype(np.float32); solid = (o > .97).astype(np.float32); den = G(solid, 5 * u)[..., None]; ins = G(pb * solid[..., None], 5 * u) / np.maximum(den, 1e-3)
                ed = ((o > .004) & (o < .97) & (den[..., 0] > .02)).astype(np.float32); c[box] = np.clip(np.where(ed[..., None] > 0, ins * .8 + pb * .2, pb), 0, 255).astype(np.uint8); rim[box] = (np.minimum(G(ed, .8) * 1.6, 1) * 255).astype(np.uint8)[..., None]
            if A.fg: ef.stdin.write(np.concatenate([c, rim], 2).tobytes())
            if A.sheet and n % max(1, round(dur * eval(rate) / 24)) == 0: chk.append(cv2.resize((c * out[..., None] + np.array([255, 0, 255.]) * (1 - out[..., None])).astype(np.uint8)[:, :, ::-1], (360, round(H * 360 / W)), interpolation=cv2.INTER_AREA))
        n += 1
    for e in (eo, ef):
        if e: e.stdin.close(); e.wait()
    if A.sheet and chk: chk = chk[:24]; chk += [chk[0] * 0] * (-len(chk) % 6); cv2.imwrite(A.sheet, np.vstack([np.hstack(chk[i:i + 6]) for i in range(0, len(chk), 6)]), [1, 88])
    print(f"matte written: {n} frames, {OW}x{OH}, {decide.jumps} jump cuts, {('moving camera, no room to learn' if moving else 'too little room in view to learn') if room is None else 'room learned' + (f', not used on {decide.away} frames that do not match it' if decide.away else '')}, {A.out}")
    if not n: sys.exit("no frames came out")


if __name__ == "__main__": main()
