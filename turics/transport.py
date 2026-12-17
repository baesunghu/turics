"""Byte transport under the protocol: how lines actually reach the Arduino.

LauncherLink only calls write_line / read_line / close, so swapping USB serial
for something else (Bluetooth, I2C, a simulator) means writing one class here.

  DummyTransport   no Arduino yet: sends go nowhere (optionally printed),
                   nothing is ever received. The link then estimates pan
                   from time, so the scan logic still runs.
  SerialTransport  real USB/UART serial (pyserial).
"""
import time


class Transport:
    connected = False

    def write_line(self, line):
        """Send one line (without '\\n')."""
        raise NotImplementedError

    def read_line(self):
        """Return one received line (str), or None if nothing arrived (may block briefly)."""
        raise NotImplementedError

    def close(self):
        pass


class DummyTransport(Transport):
    """Placeholder while no Arduino is attached."""

    def __init__(self, echo=False):
        self.echo = echo  # True: print every line that would be sent

    def write_line(self, line):
        if self.echo:
            print(f"[Link->] {line}")
        # TODO(Arduino): nothing to send to yet
        pass

    def read_line(self):
        # TODO(Arduino): nothing to receive yet
        time.sleep(0.05)
        return None


class SerialTransport(Transport):
    def __init__(self, port, baud=115200):
        import serial  # only needed when a real Arduino is used
        self._serial = serial
        self.ser = serial.Serial(port, baud, timeout=0.05, write_timeout=0.1)
        time.sleep(2)  # Arduino resets when the port opens
        self.connected = True

    def write_line(self, line):
        try:
            self.ser.write((line + "\n").encode())
        except self._serial.SerialException as e:
            print(f"[Serial Error] {e}")

    def read_line(self):
        try:
            line = self.ser.readline().decode(errors="ignore").strip()
        except self._serial.SerialException:
            time.sleep(0.1)
            return None
        return line or None

    def close(self):
        if self.ser.is_open:
            self.ser.close()


def open_transport(port, baud=115200, echo=False):
    """port=None or "dummy" -> DummyTransport. Otherwise try serial, fall back to dummy."""
    if port in (None, "", "dummy"):
        print("[Link] dummy transport (no Arduino)")
        return DummyTransport(echo)
    try:
        t = SerialTransport(port, baud)
        print(f"[Link] serial {port} @ {baud}")
        return t
    except Exception as e:
        print(f"[Link] serial unavailable ({e}) -> dummy transport")
        return DummyTransport(echo)
