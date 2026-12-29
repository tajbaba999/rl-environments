"""Run the nested SFT package from the repository root."""

if __package__:
    from .sft.evaluate import main
else:
    from sft.evaluate import main


if __name__ == "__main__":
    main()
