"""Run the nested SFT package from the repository root."""

if __package__:
    from .sft.train import main
else:
    from sft.train import main


if __name__ == "__main__":
    main()
