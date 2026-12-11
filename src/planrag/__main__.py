"""Unified command entry point."""
import sys


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == 'generate':
        from planrag.generate_cli import main as generate
        return generate(args[1:])
    if not args or args == ['--help'] or args == ['-h']:
        print('Usage: python -m planrag {upload,generate} ...\nUse upload --help or generate --help for options.')
        return 0
    from planrag.upload_cli import main as upload
    return upload(args)

if __name__ == '__main__':
    raise SystemExit(main())
