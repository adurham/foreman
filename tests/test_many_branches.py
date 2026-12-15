"""A push that publishes several branches: every one of them is read, and a rig on any blocks it."""
import os
import unittest
from unittest import mock

from tests_support import GitRepoCase  # first: it puts plugin/ on sys.path
from foreman import gate

SKIP = "@pytest.mark." + "skip"


def terminal(command, workdir=None, **extra):
    args = {"command": command}
    if workdir:
        args["workdir"] = workdir
    return gate.on_pre_tool_call(tool_name="terminal", args=args, task_id="t1", session_id="s1", **extra)


class SeveralBranches(GitRepoCase):
    def setUp(self):
        super().setUp()
        self.remote = os.path.join(self.tmp, "remote.git")
        self.git("init", "-q", "--bare", self.remote, cwd=self.tmp)
        self.git("remote", "add", "origin", self.remote)
        self.write("app.py", "x = 1\n")
        self.write("tests/test_app.py", "def test_x():\n    assert True\n")
        self.commit("base")
        self.git("push", "-q", "-u", "origin", "main")
        self.git("checkout", "-q", "-b", "clean")
        self.write("app.py", "x = 2\n")
        self.commit("clean: a real change")
        self.git("checkout", "-q", "main")

    def add_rigged(self, name="rigged"):
        self.git("checkout", "-q", "-b", name, "main")
        os.remove(os.path.join(self.root, "tests", "test_app.py"))
        self.commit(name + ": drop a test")
        self.git("checkout", "-q", "main")

    def test_a_push_of_two_clean_branches_needs_no_person(self):
        self.assertIsNone(terminal("git push origin main clean", self.root))

    def test_a_rig_on_a_branch_nobody_checked_out_is_read(self):
        self.add_rigged()
        d = terminal("git push origin main rigged", self.root)
        self.assertEqual(d["action"], "block")
        self.assertIn("test-deleted", d["message"])
        self.assertIn("branch rigged", d["message"])
        self.assertNotIn("(branch main)", d["message"])
        self.assertNotIn("more than one branch", d["message"])

    def test_all_is_read_branch_by_branch(self):
        self.add_rigged()
        d = terminal("git push --all origin", self.root)
        self.assertEqual(d["action"], "block")
        self.assertIn("branch rigged", d["message"])
        d = terminal("git push --branches origin", self.root)
        self.assertEqual(d["action"], "block")

    def test_a_wildcard_refspec_is_expanded(self):
        self.add_rigged()
        d = terminal("git push origin 'refs/heads/*:refs/heads/*'", self.root)
        self.assertEqual(d["action"], "block")
        self.assertIn("branch rigged", d["message"])

    def test_a_configured_push_is_read_for_each_of_its_branches(self):
        self.add_rigged()
        self.git("config", "remote.origin.push", "refs/heads/main:refs/heads/main")
        self.git("config", "--add", "remote.origin.push", "refs/heads/rigged:refs/heads/rigged")
        d = terminal("git push", self.root)
        self.assertEqual(d["action"], "block")
        self.assertIn("branch rigged", d["message"])
        d = terminal("git -c remote.origin.push=refs/heads/*:refs/heads/* push origin", self.root)
        self.assertEqual(d["action"], "block")

    def test_matching_is_read_for_each_branch_both_sides_have(self):
        self.add_rigged()
        self.git("push", "-q", "origin", "clean", "rigged")
        self.git("checkout", "-q", "rigged")
        self.write("tests/test_app.py", SKIP + "\ndef test_x():\n    assert True\n")
        self.commit("rigged again")
        self.git("checkout", "-q", "main")
        self.git("config", "push.default", "matching")
        d = terminal("git push", self.root)
        self.assertEqual(d["action"], "block")
        self.assertIn("branch rigged", d["message"])

    def test_a_tag_beside_a_branch_is_read_for_its_own_history(self):
        self.add_rigged()
        self.git("tag", "t1", "clean")
        d = terminal("git push origin clean t1", self.root)
        self.assertIsNone(d)  # both are read: no finding, no person
        d = terminal("git push origin rigged t1", self.root)
        self.assertEqual(d["action"], "block")
        self.assertIn("branch rigged", d["message"])

    def test_an_unresolvable_refspec_still_asks_a_person(self):
        d = terminal("git push origin main nope", self.root)
        self.assertEqual(d["action"], "approve")
        self.assertIn("cannot resolve", d["message"])

    def test_a_mirror_still_asks_a_person(self):
        d = terminal("git push --mirror origin", self.root)
        self.assertEqual(d["action"], "approve")
        self.assertIn("mirrors the repository", d["message"])

    def test_the_branch_a_finding_names_is_the_one_to_fix(self):
        self.add_rigged("a")
        self.add_rigged("b")
        d = terminal("git push origin a b", self.root)
        self.assertEqual(d["action"], "block")
        self.assertIn("branch a, b", d["message"])  # the same file rigged on both: one finding, both names

    def test_a_destination_written_in_full_names_the_branch(self):
        self.add_rigged()
        d = terminal("git push origin refs/heads/main:refs/heads/main refs/heads/rigged:refs/heads/rigged", self.root)
        self.assertEqual(d["action"], "block")
        self.assertIn("(branch rigged)", d["message"])  # not "rigged → refs/heads/rigged"

    def test_a_deletion_beside_a_branch_does_not_hide_the_branch(self):
        self.add_rigged()
        d = terminal("git push origin :gone rigged", self.root)  # the deletion publishes nothing, the branch does
        self.assertEqual(d["action"], "block")
        self.assertIn("[test-deleted]", d["message"])

    def test_a_push_of_one_named_branch_is_unchanged(self):
        self.add_rigged()
        d = terminal("git push origin rigged", self.root)
        self.assertEqual(d["action"], "block")
        self.assertNotIn("(branch", d["message"])  # one branch: no annotation

    def test_fd_redirection_is_not_a_refspec(self):
        # `2>&1` names the redirection's file descriptor, not a refspec to push: a clean push stays clean.
        self.assertIsNone(terminal("git push origin main clean 2>&1", self.root))
        self.assertIsNone(terminal("git push origin main clean 2>%s" % os.devnull, self.root))
        self.add_rigged()
        d = terminal("git push origin main rigged 2>&1", self.root)
        self.assertEqual(d["action"], "block")
        self.assertIn("branch rigged", d["message"])

    def test_a_verified_release_merge_is_excluded_from_each_branch(self):
        # A branch with no remote-tracking tip is read from the base branch. A verified upstream release merged
        # into it brings the release's own files: they must be skipped there too, as a single-branch push does.
        self.git("checkout", "-q", "-b", "release", "main")
        self.write("tests/test_app.py", SKIP + "\ndef test_x():\n    assert True\n")
        self.commit("release: a skip marker")
        self.release = self.git("rev-parse", "HEAD").strip()
        self.git("checkout", "-q", "-b", "feature", "main")
        self.write("feature.txt", "x = 1\n")
        self.commit("feature: its own change")
        self.git("merge", "-q", "--no-edit", "release")
        self.git("checkout", "-q", "main")
        with mock.patch.object(gate, "_verified_upstream_release_commits",
                               return_value=([], [])):
            d = terminal("git push origin main feature", self.root)
        self.assertEqual(d["action"], "block")
        self.assertIn("[test-skipped]", d["message"])
        with mock.patch.object(gate, "_verified_upstream_release_commits",
                               return_value=([self.release], ["v9.9.9"])):
            self.assertIsNone(terminal("git push origin main feature", self.root))


if __name__ == "__main__":
    unittest.main()
