"""CLI router. Load PyTorch only for the HPC commands."""
import sys


def main():
    if sys.argv[1:2] == ["supabase"]:
        from secure_rag.controllers.cli import supabase_main
        supabase_main(sys.argv[2:])
    elif sys.argv[1:2] == ["local"]:
        from secure_rag.controllers.cli import local_main
        local_main(sys.argv[2:])
    elif sys.argv[1:2] == ["evaluate"]:
        from secure_rag.controllers.evaluate import main as evaluate
        evaluate(sys.argv[2:])
    else:
        from secure_rag.controllers.hpc import main as hpc_main
        hpc_main()


if __name__ == "__main__":
    main()
