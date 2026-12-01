"""Anchored file access and immutable publication for physical MPO metadata."""
from contextlib import contextmanager
import os
from pathlib import Path
import stat
import uuid


def relative_parts(path):
    if type(path) is not str or not path or '\\' in path or ':' in path or '\0' in path:
        raise ValueError('invalid artifact-relative path')
    parts = path.split('/')
    devices = {'CON', 'PRN', 'AUX', 'NUL', *(f'COM{i}' for i in range(1, 10)),
               *(f'LPT{i}' for i in range(1, 10))}
    for part in parts:
        if (not part or part in ('.', '..') or part.endswith(('.', ' ')) or
                any(ord(c) < 32 or c in '<>"|?*' for c in part) or
                part.split('.')[0].upper() in devices):
            raise ValueError('invalid artifact-relative path component')
    return parts


def _plain(info, predicate):
    if (not predicate(info.st_mode) or
            getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise ValueError('artifact path has wrong type or is a link')


def _outside_payload(info, payload):
    if os.path.samestat(info, payload):
        raise ValueError('logical binding must be outside its immutable payload')


class VisibleBindingError(OSError):
    """Link was created, but persistence or staging-file cleanup is uncertain."""


class Directory:
    def __init__(self, path, fd):
        self.path = path
        self.fd = fd

    def _name(self, name):
        if len(relative_parts(name)) != 1:
            raise ValueError('expected a single artifact member')
        return self.path / name if self.fd is None else name

    def length(self, name):
        info = os.stat(self._name(name), dir_fd=self.fd, follow_symlinks=False)
        _plain(info, stat.S_ISREG)
        return info.st_size

    def info(self):
        return os.lstat(self.path) if self.fd is None else os.fstat(self.fd)

    @contextmanager
    def reader(self, name):
        member = self._name(name)
        if self.fd is None:
            _plain(os.lstat(member), stat.S_ISREG)
        flags = (os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0)
                 | getattr(os, 'O_BINARY', 0))
        fd = os.open(member, flags, dir_fd=self.fd)
        with os.fdopen(fd, 'rb', buffering=0) as stream:
            info = os.fstat(fd)
            _plain(info, stat.S_ISREG)
            yield stream, info.st_size

    def publish(self, name, raw, *, before_commit=None, after_commit=None):
        """Commit exclusive immutable bytes with the platform's no-replace operation."""
        final = self._name(name)
        staged = self._name('.binding-' + uuid.uuid4().hex + '.pending')
        flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, 'O_BINARY', 0)
        fd = os.open(staged, flags, 0o600, dir_fd=self.fd)
        visible = moved = False
        try:
            with os.fdopen(fd, 'wb') as stream:
                if stream.write(raw) != len(raw):
                    raise OSError('incomplete logical binding write')
                stream.flush()
                if os.fstat(stream.fileno()).st_size != len(raw):
                    raise OSError('logical binding length changed')
                os.fsync(stream.fileno())
            if before_commit is not None:
                before_commit()
            if self.fd is None:
                # Windows os.rename refuses an existing destination. The
                # POSIX counterpart replaces it, hence the hard-link path.
                # The Windows host branch cannot fsync the directory.
                os.rename(staged, final)
                moved = True
            else:
                os.link(staged, final, src_dir_fd=self.fd, dst_dir_fd=self.fd)
            visible = True
            if after_commit is not None:
                after_commit()
        finally:
            try:
                if not moved:
                    os.unlink(staged, dir_fd=self.fd)
                if visible and self.fd is not None:
                    os.fsync(self.fd)
            except OSError as error:
                if visible:
                    raise VisibleBindingError('binding is visible; publication durability uncertain') from error
                raise


@contextmanager
def directory(base, parts, *, outside=None):
    """Walk a caller-authorized base, optionally excluding an identified payload ancestor."""
    path = Path(base)
    if os.name == 'nt':
        # Host verification requires a stable tree throughout traversal and
        # use. Python on Windows lacks the target's descriptor-relative
        # operations, so component checks cannot protect against renames.
        for i in range(len(parts) + 1):
            if i:
                path = path / parts[i - 1]
            info = os.lstat(path)
            _plain(info, stat.S_ISDIR)
            if outside is not None:
                _outside_payload(info, outside)
        yield Directory(path, None)
        return
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(path, flags)
    try:
        if outside is not None:
            _outside_payload(os.fstat(fd), outside)
        for component in parts:
            child = os.open(component, flags, dir_fd=fd)
            os.close(fd)
            fd = child
            if outside is not None:
                _outside_payload(os.fstat(fd), outside)
        yield Directory(None, fd)
    finally:
        os.close(fd)
