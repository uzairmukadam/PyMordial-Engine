from .game import PlayabilityTestbed


def main() -> int:
    testbed = PlayabilityTestbed()
    testbed.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
