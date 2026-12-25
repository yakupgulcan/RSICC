import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock, patch

from drive_checkpoints import DriveCheckpoints, checksum


class FakeHttpError(Exception):
    """Same attributes as googleapiclient.errors.HttpError."""


def http_error(status, content):
    error = FakeHttpError(status)
    error.resp, error.content = MagicMock(status=status), content
    return error


class DriveCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / 'checkpoint_resnet101_MCCFormers_diff_as_Q_trans.pth.tar'
        self.path.write_bytes(b'checkpoint contents')
        self.service = MagicMock()
        self.files = self.service.files.return_value
        self.files.get.return_value.execute.return_value = {
            'mimeType': 'application/vnd.google-apps.folder',
        }
        self.store = DriveCheckpoints('run-folder', self.service)
        self.files.list.return_value.execute.return_value = {'files': [{'id': 'previous'}]}
        self.files.get.return_value.execute.return_value = {
            'name': self.path.name, 'parents': ['run-folder'], 'trashed': False,
        }
        self.files.create.return_value.next_chunk.return_value = (None, {
            'id': 'uploaded', 'size': str(self.path.stat().st_size),
            'md5Checksum': checksum(self.path),
        })
        # No Google dependency or network access is needed for these tests.
        googleapi = ModuleType('googleapiclient')
        http = ModuleType('googleapiclient.http')
        http.MediaFileUpload = MagicMock()
        self.modules = patch.dict('sys.modules', {'googleapiclient': googleapi,
                                                  'googleapiclient.http': http})
        self.modules.start()
        self.addCleanup(self.modules.stop)

    def test_verified_upload_deletes_only_captured_previous_id(self):
        self.store.upload(self.path)
        self.files.update.assert_called_once_with(
            fileId='uploaded', body={'name': self.path.name}, fields='id')
        self.files.delete.assert_called_once_with(fileId='previous')

    def test_checksum_failure_retains_previous_checkpoint(self):
        self.files.create.return_value.next_chunk.return_value[1]['md5Checksum'] = 'wrong'
        with self.assertRaisesRegex(RuntimeError, 'verification failed'):
            self.store.upload(self.path)
        self.files.delete.assert_not_called()
        self.files.update.assert_not_called()

    def test_upload_failure_retains_previous_checkpoint(self):
        self.files.create.return_value.next_chunk.side_effect = OSError('upload failed')
        with patch('drive_checkpoints.time.sleep'), self.assertRaises(OSError):
            self.store.upload(self.path)
        self.files.delete.assert_not_called()

    def test_network_error_during_a_chunk_resumes_the_upload(self):
        chunk = self.files.create.return_value.next_chunk
        chunk.side_effect = [TimeoutError('The read operation timed out'), (None, None), chunk.return_value]
        with patch('drive_checkpoints.time.sleep') as sleep:
            self.store.upload(self.path)
        self.assertEqual(chunk.call_count, 3)
        sleep.assert_called_once_with(1)
        self.files.delete.assert_called_once_with(fileId='previous')

    def test_rate_limit_after_a_timeout_resumes_the_upload(self):
        # Drive can answer the status request that follows a timeout with a rate-limit error.
        chunk = self.files.create.return_value.next_chunk
        limited = http_error(403, b'{"error": {"errors": [{"reason": "rateLimitExceeded"}]}}')
        chunk.side_effect = [TimeoutError('The read operation timed out'), limited, chunk.return_value]
        with patch('drive_checkpoints.time.sleep') as sleep:
            self.store.upload(self.path)
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [1, 2])
        self.files.delete.assert_called_once_with(fileId='previous')

    def test_full_storage_is_not_retried(self):
        chunk = self.files.create.return_value.next_chunk
        chunk.side_effect = http_error(403, b'{"error": {"errors": [{"reason": "storageQuotaExceeded"}]}}')
        with patch('drive_checkpoints.time.sleep') as sleep, self.assertRaises(FakeHttpError):
            self.store.upload(self.path)
        sleep.assert_not_called()
        self.files.delete.assert_not_called()

    def test_changed_previous_file_is_not_deleted(self):
        self.files.get.return_value.execute.return_value['parents'] = ['other-folder']
        with self.assertRaisesRegex(RuntimeError, 'automatic deletion stopped'):
            self.store.upload(self.path)
        self.files.delete.assert_not_called()

    def test_delete_failure_is_reported(self):
        self.files.delete.return_value.execute.side_effect = OSError('delete failed')
        with self.assertRaises(OSError):
            self.store.upload(self.path)

    def test_unmanaged_filename_is_rejected(self):
        with self.assertRaises(ValueError):
            self.store.files('unrelated.pth.tar')
        self.files.list.assert_not_called()


class PostponedUploadTests(unittest.TestCase):
    """A Drive failure at one epoch must not stop training, nor leave a mismatched pair on Drive."""
    LATEST, BEST = 'checkpoint_X.pth.tar', 'BEST_checkpoint_X.pth.tar'

    def setUp(self):
        service = MagicMock()
        service.files.return_value.get.return_value.execute.return_value = {
            'mimeType': 'application/vnd.google-apps.folder'}
        self.store = DriveCheckpoints('run-folder', service)
        self.drive = {}  # file name -> epoch stored on Drive
        self.epoch = 0
        self.failing = {}  # epoch -> (file name, error)
        self.store.upload = self.upload

    def upload(self, path):
        name, error = self.failing.get(self.epoch, (None, None))
        if name == path.name:
            raise error
        self.drive[path.name] = self.epoch

    def save(self, epoch, is_best):
        self.epoch = epoch
        self.store.upload_or_postpone([self.BEST, self.LATEST] if is_best else [self.LATEST])

    def test_failed_upload_is_done_after_the_next_epoch(self):
        self.failing = {2: (self.LATEST, http_error(403, b'rateLimitExceeded'))}
        self.save(1, True)
        self.save(2, False)
        self.assertEqual(self.drive, {self.BEST: 1, self.LATEST: 1})
        self.save(3, False)
        self.assertEqual(self.drive, {self.BEST: 1, self.LATEST: 3})
        self.assertEqual(self.store.pending, [])

    def test_latest_waits_for_a_failed_best(self):
        self.failing = {2: (self.BEST, http_error(403, b'rateLimitExceeded'))}
        self.save(1, True)
        self.save(2, True)
        self.assertEqual(self.drive, {self.BEST: 1, self.LATEST: 1})
        self.save(3, False)  # not an improvement, but the best file of epoch 2 is still due
        self.assertEqual(self.drive, {self.BEST: 3, self.LATEST: 3})

    def test_failure_after_the_last_epoch_is_raised(self):
        self.failing = {1: (self.LATEST, http_error(403, b'rateLimitExceeded'))}
        self.save(1, False)
        with self.assertRaises(FakeHttpError):
            self.store.upload_pending()
        self.failing = {}
        self.store.upload_pending()
        self.assertEqual(self.drive, {self.LATEST: 1})

    def test_permanent_error_still_stops_training(self):
        self.failing = {1: (self.LATEST, http_error(403, b'storageQuotaExceeded'))}
        with self.assertRaises(FakeHttpError):
            self.save(1, False)


if __name__ == '__main__':
    unittest.main()
