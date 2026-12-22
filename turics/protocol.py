"""Pi <-> Arduino line protocol: the single place where message formats live.

One ASCII line per message, '\\n' terminated, comma separated, angles in degrees
(pan: right +, tilt: up +).  The Arduino sketch must implement the same table.

  Pi -> Arduino                         function
    S,<tilt>          scan turn           scan(tilt)
    G,<az>,<el>       go to absolute      goto(az, el)
    A,<dpan>,<dtilt>  relative move       move_by(dpan, dtilt)
    U                 ultrasonic ping     ping()
    F,<rpm>           spin up and fire    fire(rpm)
    H                 halt                halt()
    T,<ax>,<ay>       target offset       target(ax, ay)     (fixed mode)
    N                 no target           no_target()        (fixed mode)

  Arduino -> Pi                         parse() result
    P,<pan>,<tilt>    pose, >= 50 Hz      ("pose", pan, tilt)
    D                 arrived at G        ("done",)
    R,<cm>            distance reply      ("range", cm)

To add a command: add a builder here, call it from turics/link.py, and add the
same letter to the Arduino sketch.
"""


def _f(v):
    return f"{float(v):.2f}"


# ---------- Pi -> Arduino ----------
def scan(tilt):
    return f"S,{_f(tilt)}"


def goto(az, el):
    return f"G,{_f(az)},{_f(el)}"


def move_by(dpan, dtilt):
    return f"A,{_f(dpan)},{_f(dtilt)}"


def ping():
    return "U"


def fire(rpm):
    return f"F,{_f(rpm)}"


def halt():
    return "H"


def target(ax, ay):
    return f"T,{_f(ax)},{_f(ay)}"


def no_target():
    return "N"


# ---------- Arduino -> Pi ----------
def parse(line):
    """Decode one received line. Returns a tuple, or None if unknown/broken."""
    line = line.strip()
    if not line:
        return None
    kind, _, rest = line.partition(",")
    try:
        vals = [float(x) for x in rest.split(",")] if rest else []
    except ValueError:
        return None
    if kind == "P" and vals:
        return ("pose", vals[0], vals[1] if len(vals) > 1 else None)
    if kind == "D":
        return ("done",)
    if kind == "R" and vals:
        return ("range", vals[0])
    return None
