# Security

The Heretic Project takes security seriously. We protect ourselves from supply chain attacks
by locking dependency versions with [`uv`](https://docs.astral.sh/uv/), delaying updates by 7 days,
and automatically monitoring dependencies for security advisories. All code that is committed to
the `master` branch undergoes rigorous inspection from both human maintainers and automated systems.

We also employ cryptographic signatures to ensure that both the official releases and individual
code commits are verifiable.

## Verifying maintainer commits

The maintainer of Heretic (formerly Philipp Emanuel Weidmann, now Vinay Umrethe) signs every commit made by them with their GPG key.

> [!NOTE]
> We use **GitHub Pull Requests** for all contributions that are merged into the `master` branch of Heretic, including the commits created by the maintainers with write access to the repository.
>
> Since the PR is merged on GitHub, all commits created to the master branch by the squash and merge all commits of the PR method are signed using GitHub's verified signature.
>
> As per the master branch ruleset, we also require all users to sign their individual commits in their PR's branch before it's eligible for a merge, either with GPG or SSH.

You can verify those commits as follows:

1. Download the GPG key from either GitHub [`p-e-w.gpg`](https://github.com/p-e-w.gpg) and [`Vinay-Umrethe.gpg`](https://github.com/Vinay-Umrethe.gpg) or Codeberg [`p-e-w.gpg`](https://codeberg.org/p-e-w.gpg).

2. Import the key into your keyring with `gpg --import p-e-w.gpg` and `gpg --import Vinay-Umrethe.gpg`.

3. You can now verify individual commits with `git verify-commit <commit-hash>`, or view signatures for all commits with `git log --show-signature`.
