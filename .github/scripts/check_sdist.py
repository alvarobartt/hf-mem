import argparse
import tarfile


class PaxTarInfo(tarfile.TarInfo):
    @classmethod
    def frombuf(cls, buf: bytes | bytearray, encoding: str, errors: str) -> "PaxTarInfo":
        member = super().frombuf(buf, encoding, errors)
        # PAX uses POSIX headers and only needs extended records for extra metadata.
        if buf[257:265] != tarfile.POSIX_MAGIC or member.type in tarfile.GNU_TYPES:
            raise ValueError(f"{member.name!r} uses a non-PAX tar header")
        return member


def main() -> None:
    parser = argparse.ArgumentParser(description="Check the tar headers in a source distribution.")
    parser.add_argument("archive")
    args = parser.parse_args()
    try:
        with tarfile.open(args.archive, "r:gz", tarinfo=PaxTarInfo) as archive:
            archive.getmembers()
    except (tarfile.TarError, ValueError) as error:
        parser.exit(1, f"{args.archive}: {error}\n")


if __name__ == "__main__":
    main()
