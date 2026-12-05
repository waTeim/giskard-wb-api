"""Object storage access over the S3 API, for one or more named stores (MinIO,
Cloudflare R2, ...). All credentials stay in this process; callers only get
object metadata and short-lived presigned GET URLs.

boto3 is synchronous, so every network call runs in a worker thread.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import BinaryIO, Protocol

import boto3
from boto3.s3.transfer import TransferConfig
from botocore.config import Config as BotoConfig
from botocore.exceptions import ClientError

from .config import StoreConfig


@dataclass(frozen=True)
class StoredObject:
    key: str
    size: int
    last_modified: datetime | None = None
    etag: str | None = None


@dataclass(frozen=True)
class FileRecord:
    """An object's size and SHA-256, as the trainer's inventories record them."""

    size: int
    sha256: str


# Streamed copies between stores. A streamed source can't be re-read, so boto3 buffers
# each part in memory: 4 parts of 32 MiB (about 128 MiB) keep a copy well inside the
# server's memory limit, and allow objects up to 320 GB (10,000 parts).
_COPY = TransferConfig(multipart_threshold=32 << 20, multipart_chunksize=32 << 20, max_concurrency=4)
_COPY.max_in_memory_upload_chunks = 4  # an s3transfer setting boto3's constructor doesn't take
_READ = 8 << 20


class _HashingReader:
    """A file-like view of a streaming body that hashes and counts what is read."""

    def __init__(self, body, progress: Callable[[int], None] | None):
        self._body = body
        self._progress = progress
        self.digest = hashlib.sha256()
        self.size = 0

    def read(self, n: int = -1) -> bytes:
        chunk = self._body.read(n if n is not None and n >= 0 else None)
        if chunk:
            self.digest.update(chunk)
            self.size += len(chunk)
            if self._progress:
                self._progress(self.size)
        return chunk


@dataclass(frozen=True)
class ListResult:
    objects: list[StoredObject]
    truncated: bool


@dataclass(frozen=True)
class DirListing:
    """One level under a prefix: sub-prefixes ("folders", ending in '/') and objects."""

    folders: list[str]
    objects: list[StoredObject]
    # Opaque token for the next page, if any.
    cursor: str | None


class ObjectStorage(Protocol):
    """Every call names the store (a key of `Config.stores`) holding the bucket."""

    async def object_exists(self, store: str, bucket: str, key: str) -> bool: ...

    async def prefix_has_objects(self, store: str, bucket: str, prefix: str) -> bool:
        """True if at least one object exists under the prefix."""
        ...

    async def list(self, store: str, bucket: str, prefix: str, max_objects: int) -> ListResult: ...

    async def list_dir(self, store: str, bucket: str, prefix: str, limit: int, cursor: str | None) -> DirListing:
        """One level under `prefix` (delimiter '/'), at most `limit` entries per page."""
        ...

    async def put_object(self, store: str, bucket: str, key: str, body: str, content_type: str) -> None: ...

    async def get_text(self, store: str, bucket: str, key: str, max_bytes: int) -> str | None:
        """A small object's content as UTF-8 text, or None if it doesn't exist.

        Raises ValueError if the object is larger than `max_bytes`.
        """
        ...

    def presign_get(self, store: str, bucket: str, key: str, ttl_seconds: int) -> str: ...

    async def head(self, store: str, bucket: str, key: str) -> StoredObject | None:
        """The object's size, or None if it doesn't exist."""
        ...

    async def hash_object(self, store: str, bucket: str, key: str) -> FileRecord:
        """Reads the whole object and returns its size and SHA-256."""
        ...

    async def copy_between(
        self,
        source: tuple[str, str, str],
        target: tuple[str, str, str],
        sha256: str | None = None,
        progress: Callable[[int], None] | None = None,
    ) -> FileRecord:
        """Streams object `source` (store, bucket, key) to `target`, hashing it on the way.
        With `sha256`, the target gets it as `sha256` metadata, and a copy whose content
        differs is deleted and raises ValueError. `progress` gets the bytes copied so far
        (from a worker thread)."""
        ...

    async def delete_object(self, store: str, bucket: str, key: str) -> None: ...

    def open_read(self, store: str, bucket: str, key: str, first: int | None = None, last: int | None = None):
        """A file-like stream of the object, or of bytes `first`..`last` (inclusive) of it.
        Blocking: call it from a worker thread."""
        ...

    async def write_object(
        self, store: str, bucket: str, key: str, produce: Callable[[BinaryIO], None]
    ) -> FileRecord:
        """Streams what `produce` writes (in a worker thread) into a new object. If `produce`
        raises, the object is not left behind and the error is raised here."""
        ...


class S3Storage:
    """ObjectStorage over the configured stores, one S3Store each."""

    def __init__(self, stores: Mapping[str, StoreConfig]):
        self._stores = {name: S3Store(config) for name, config in stores.items()}

    def _get(self, store: str) -> S3Store:
        try:
            return self._stores[store]
        except KeyError:
            raise ValueError(f'Unknown store "{store}"') from None

    async def object_exists(self, store: str, bucket: str, key: str) -> bool:
        return await self._get(store).object_exists(bucket, key)

    async def prefix_has_objects(self, store: str, bucket: str, prefix: str) -> bool:
        return await self._get(store).prefix_has_objects(bucket, prefix)

    async def list(self, store: str, bucket: str, prefix: str, max_objects: int) -> ListResult:
        return await self._get(store).list(bucket, prefix, max_objects)

    async def list_dir(self, store: str, bucket: str, prefix: str, limit: int, cursor: str | None) -> DirListing:
        return await self._get(store).list_dir(bucket, prefix, limit, cursor)

    async def put_object(self, store: str, bucket: str, key: str, body: str, content_type: str) -> None:
        await self._get(store).put_object(bucket, key, body, content_type)

    async def get_text(self, store: str, bucket: str, key: str, max_bytes: int) -> str | None:
        return await self._get(store).get_text(bucket, key, max_bytes)

    def presign_get(self, store: str, bucket: str, key: str, ttl_seconds: int) -> str:
        return self._get(store).presign_get(bucket, key, ttl_seconds)

    async def head(self, store: str, bucket: str, key: str) -> StoredObject | None:
        return await asyncio.to_thread(self._get(store).head, bucket, key)

    async def hash_object(self, store: str, bucket: str, key: str) -> FileRecord:
        return await asyncio.to_thread(self._get(store).hash_object, bucket, key)

    async def copy_between(
        self,
        source: tuple[str, str, str],
        target: tuple[str, str, str],
        sha256: str | None = None,
        progress: Callable[[int], None] | None = None,
    ) -> FileRecord:
        src, dst = self._get(source[0]), self._get(target[0])
        return await asyncio.to_thread(dst.upload_from, src, source[1], source[2], target[1], target[2], sha256, progress)

    async def delete_object(self, store: str, bucket: str, key: str) -> None:
        await asyncio.to_thread(self._get(store).delete, bucket, key)

    def open_read(self, store: str, bucket: str, key: str, first: int | None = None, last: int | None = None):
        return self._get(store).open_read(bucket, key, first, last)

    async def write_object(
        self, store: str, bucket: str, key: str, produce: Callable[[BinaryIO], None]
    ) -> FileRecord:
        return await asyncio.to_thread(self._get(store).write_from, bucket, key, produce)


class S3Store:
    """One S3-compatible store."""

    def __init__(self, config: StoreConfig):
        def client(endpoint: str):
            return boto3.client(
                's3',
                endpoint_url=endpoint,
                region_name=config.region,
                aws_access_key_id=config.access_key,
                aws_secret_access_key=config.secret_key,
                config=BotoConfig(
                    signature_version='s3v4',
                    s3={'addressing_style': 'path' if config.force_path_style else 'auto'},
                    # Only send/verify checksums when the operation requires them; some
                    # S3-compatible stores reject the default CRC headers of newer boto3.
                    request_checksum_calculation='when_required',
                    response_checksum_validation='when_required',
                ),
            )

        self._client = client(config.endpoint)
        self._presign_client = client(config.public_endpoint)

    def _object_exists(self, bucket: str, key: str) -> bool:
        try:
            self._client.head_object(Bucket=bucket, Key=key)
            return True
        except ClientError as err:
            if err.response.get('ResponseMetadata', {}).get('HTTPStatusCode') == 404:
                return False
            raise

    async def object_exists(self, bucket: str, key: str) -> bool:
        return await asyncio.to_thread(self._object_exists, bucket, key)

    async def prefix_has_objects(self, bucket: str, prefix: str) -> bool:
        out = await asyncio.to_thread(self._client.list_objects_v2, Bucket=bucket, Prefix=prefix, MaxKeys=1)
        return out.get('KeyCount', 0) > 0

    def _list(self, bucket: str, prefix: str, max_objects: int) -> ListResult:
        objects: list[StoredObject] = []
        token: str | None = None
        while True:
            params = {'Bucket': bucket, 'Prefix': prefix, 'MaxKeys': min(1000, max_objects - len(objects))}
            if token:
                params['ContinuationToken'] = token
            out = self._client.list_objects_v2(**params)
            for o in out.get('Contents', []):
                if not o.get('Key'):
                    continue
                etag = o.get('ETag')
                objects.append(
                    StoredObject(o['Key'], o.get('Size', 0), o.get('LastModified'), etag.replace('"', '') if etag else None)
                )
            token = out.get('NextContinuationToken') if out.get('IsTruncated') else None
            if not token or len(objects) >= max_objects:
                return ListResult(objects, token is not None)

    async def list(self, bucket: str, prefix: str, max_objects: int) -> ListResult:
        return await asyncio.to_thread(self._list, bucket, prefix, max_objects)

    def _list_dir(self, bucket: str, prefix: str, limit: int, cursor: str | None) -> DirListing:
        params = {'Bucket': bucket, 'Prefix': prefix, 'Delimiter': '/', 'MaxKeys': limit}
        if cursor:
            params['ContinuationToken'] = cursor
        out = self._client.list_objects_v2(**params)
        folders = [p['Prefix'] for p in out.get('CommonPrefixes', []) if p.get('Prefix')]
        objects = [
            StoredObject(o['Key'], o.get('Size', 0), o.get('LastModified'))
            # Skip the zero-byte "folder marker" some tools create for the prefix itself.
            for o in out.get('Contents', [])
            if o.get('Key') and o['Key'] != prefix
        ]
        return DirListing(folders, objects, out.get('NextContinuationToken') if out.get('IsTruncated') else None)

    async def list_dir(self, bucket: str, prefix: str, limit: int, cursor: str | None) -> DirListing:
        return await asyncio.to_thread(self._list_dir, bucket, prefix, limit, cursor)

    async def put_object(self, bucket: str, key: str, body: str, content_type: str) -> None:
        await asyncio.to_thread(
            self._client.put_object, Bucket=bucket, Key=key, Body=body.encode(), ContentType=content_type
        )

    def _get_text(self, bucket: str, key: str, max_bytes: int) -> str | None:
        try:
            # Ask for one byte more than allowed, to tell "exactly max_bytes" from "too large".
            out = self._client.get_object(Bucket=bucket, Key=key, Range=f'bytes=0-{max_bytes}')
        except ClientError as err:
            code = err.response.get('Error', {}).get('Code')
            if code in ('NoSuchKey', '404'):
                return None
            if code == 'InvalidRange':  # an empty object has no byte 0
                return ''
            raise
        body = out['Body'].read(max_bytes + 1)
        if len(body) > max_bytes:
            raise ValueError(f'{bucket}/{key} is larger than {max_bytes} bytes')
        return body.decode('utf-8')

    async def get_text(self, bucket: str, key: str, max_bytes: int) -> str | None:
        return await asyncio.to_thread(self._get_text, bucket, key, max_bytes)

    def presign_get(self, bucket: str, key: str, ttl_seconds: int) -> str:
        # Signing is local; no network call.
        return self._presign_client.generate_presigned_url(
            'get_object', Params={'Bucket': bucket, 'Key': key}, ExpiresIn=ttl_seconds
        )

    def head(self, bucket: str, key: str) -> StoredObject | None:
        try:
            out = self._client.head_object(Bucket=bucket, Key=key)
        except ClientError as err:
            if err.response.get('ResponseMetadata', {}).get('HTTPStatusCode') == 404:
                return None
            raise
        return StoredObject(key, out.get('ContentLength', 0), out.get('LastModified'))

    def hash_object(self, bucket: str, key: str) -> FileRecord:
        reader = _HashingReader(self._client.get_object(Bucket=bucket, Key=key)['Body'], None)
        while reader.read(_READ):
            pass
        return FileRecord(reader.size, reader.digest.hexdigest())

    def upload_from(
        self,
        source: S3Store,
        src_bucket: str,
        src_key: str,
        bucket: str,
        key: str,
        sha256: str | None,
        progress: Callable[[int], None] | None,
    ) -> FileRecord:
        reader = _HashingReader(source._client.get_object(Bucket=src_bucket, Key=src_key)['Body'], progress)
        extra = {'Metadata': {'sha256': sha256}} if sha256 else {}
        self._client.upload_fileobj(reader, bucket, key, ExtraArgs=extra, Config=_COPY)
        record = FileRecord(reader.size, reader.digest.hexdigest())
        if sha256 and record.sha256 != sha256:
            self.delete(bucket, key)
            raise ValueError(f'{src_bucket}/{src_key} has SHA-256 {record.sha256}, expected {sha256}')
        return record

    def delete(self, bucket: str, key: str) -> None:
        self._client.delete_object(Bucket=bucket, Key=key)

    def open_read(self, bucket: str, key: str, first: int | None, last: int | None):
        extra = {'Range': f'bytes={first}-{last}'} if first is not None else {}
        return self._client.get_object(Bucket=bucket, Key=key, **extra)['Body']

    def write_from(self, bucket: str, key: str, produce: Callable[[BinaryIO], None]) -> FileRecord:
        """Uploads (multipart, about 128 MiB of memory) what `produce` writes into a pipe."""
        read_fd, write_fd = os.pipe()
        errors: list[BaseException] = []

        def writer() -> None:
            with os.fdopen(write_fd, 'wb', buffering=_READ) as out:
                try:
                    produce(out)
                except BaseException as err:  # reported to the uploading thread
                    errors.append(err)

        thread = threading.Thread(target=writer, name=f'write {key}', daemon=True)
        thread.start()
        reader = None
        try:
            with os.fdopen(read_fd, 'rb', buffering=_READ) as source:
                reader = _HashingReader(source, None)
                self._client.upload_fileobj(reader, bucket, key, Config=_COPY)
        except BaseException:
            # Closing the pipe above unblocks the writer; its own error, if any, is the cause.
            thread.join()
            if errors and not isinstance(errors[0], BrokenPipeError):
                raise errors[0] from None
            raise
        thread.join()
        if errors:
            self.delete(bucket, key)
            raise errors[0]
        assert reader is not None
        return FileRecord(reader.size, reader.digest.hexdigest())
