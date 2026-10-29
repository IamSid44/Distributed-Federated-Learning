"""Generate Python gRPC stubs from dfl/proto/*.proto into dfl/proto/.

    python scripts/gen_proto.py
"""

from pathlib import Path

from grpc_tools import protoc

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    protos = sorted((ROOT / "dfl" / "proto").glob("*.proto"))
    root = ROOT.as_posix()  # protoc needs the -I path to be an exact string prefix of each file
    args = ["protoc", f"-I{root}", f"--python_out={root}", f"--pyi_out={root}", f"--grpc_python_out={root}"]
    args += [p.as_posix() for p in protos]
    if protoc.main(args) != 0:
        raise SystemExit("protoc failed")
    print("generated:", ", ".join(p.stem for p in protos))


if __name__ == "__main__":
    main()
